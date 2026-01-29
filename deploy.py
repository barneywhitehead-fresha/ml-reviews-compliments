"""
SageMaker Deployment Script for Review Classifier

This script handles:
1. Packaging the model artifacts
2. Uploading to S3
3. Creating/updating the SageMaker endpoint
4. Testing the deployed endpoint

Usage:
    python deploy.py --action deploy --endpoint-name review-classifier
    python deploy.py --action test --endpoint-name review-classifier
    python deploy.py --action delete --endpoint-name review-classifier
"""

import argparse
import json
import logging
import os
import shutil
import tarfile
from datetime import datetime
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SageMakerDeployer:
    """Handles SageMaker deployment operations."""

    def __init__(
        self,
        region: str = None,
        role_arn: str = None,
        bucket: str = None
    ):
        """
        Initialize the deployer.

        Args:
            region: AWS region (default: from environment or boto3 config)
            role_arn: SageMaker execution role ARN
            bucket: S3 bucket for model artifacts
        """
        self.region = region or os.environ.get('AWS_REGION', 'eu-west-1')
        self.role_arn = role_arn or os.environ.get('SAGEMAKER_ROLE_ARN')
        self.bucket = bucket or os.environ.get('SAGEMAKER_BUCKET')

        # Initialize AWS clients
        self.session = boto3.Session(region_name=self.region)
        self.sagemaker_client = self.session.client('sagemaker')
        self.runtime_client = self.session.client('sagemaker-runtime')
        self.s3_client = self.session.client('s3')

        # Get account ID
        self.account_id = self.session.client('sts').get_caller_identity()['Account']

        if not self.bucket:
            self.bucket = f"sagemaker-{self.region}-{self.account_id}"
            logger.info(f"Using default bucket: {self.bucket}")

        logger.info(f"Initialized deployer for region: {self.region}")

    def package_model(self, output_path: str = "model.tar.gz") -> str:
        """
        Package the model and inference code into a tarball.

        Args:
            output_path: Path for the output tarball

        Returns:
            Path to the created tarball
        """
        logger.info("Packaging model artifacts...")

        # Create temporary directory for packaging
        package_dir = Path("_package_temp")
        if package_dir.exists():
            shutil.rmtree(package_dir)
        package_dir.mkdir()

        code_dir = package_dir / "code"
        code_dir.mkdir()

        # Copy inference code
        current_dir = Path(__file__).parent
        files_to_copy = [
            "inference.py",
            "requirements.txt"
        ]

        for file_name in files_to_copy:
            src = current_dir / file_name
            if src.exists():
                shutil.copy(src, code_dir / file_name)
                logger.info(f"  Added: {file_name}")

        # Create tarball
        with tarfile.open(output_path, "w:gz") as tar:
            tar.add(str(code_dir), arcname="code")

        # Cleanup
        shutil.rmtree(package_dir)

        file_size = os.path.getsize(output_path) / 1024
        logger.info(f"Created package: {output_path} ({file_size:.1f} KB)")

        return output_path

    def upload_to_s3(self, local_path: str, s3_prefix: str = "review-classifier") -> str:
        """
        Upload model package to S3.

        Args:
            local_path: Local path to the tarball
            s3_prefix: S3 prefix for the upload

        Returns:
            S3 URI of the uploaded file
        """
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        s3_key = f"{s3_prefix}/model-{timestamp}.tar.gz"
        s3_uri = f"s3://{self.bucket}/{s3_key}"

        logger.info(f"Uploading to: {s3_uri}")

        try:
            self.s3_client.upload_file(local_path, self.bucket, s3_key)
            logger.info("Upload complete")
            return s3_uri
        except ClientError as e:
            logger.error(f"Upload failed: {e}")
            raise

    def create_model(
        self,
        model_name: str,
        model_data_url: str,
        instance_type: str = "ml.m5.large"
    ) -> str:
        """
        Create a SageMaker model.

        Args:
            model_name: Name for the model
            model_data_url: S3 URI of the model artifacts
            instance_type: Instance type for inference

        Returns:
            Model ARN
        """
        logger.info(f"Creating model: {model_name}")

        # Use HuggingFace inference container
        # This has sentence-transformers pre-installed
        container_image = self._get_huggingface_image()

        try:
            response = self.sagemaker_client.create_model(
                ModelName=model_name,
                PrimaryContainer={
                    'Image': container_image,
                    'ModelDataUrl': model_data_url,
                    'Environment': {
                        'MODEL_NAME': 'all-MiniLM-L6-v2',
                        'SAGEMAKER_PROGRAM': 'inference.py',
                        'SAGEMAKER_SUBMIT_DIRECTORY': model_data_url,
                    }
                },
                ExecutionRoleArn=self.role_arn
            )
            logger.info(f"Model created: {response['ModelArn']}")
            return response['ModelArn']
        except ClientError as e:
            if e.response['Error']['Code'] == 'ValidationException' and 'already exists' in str(e):
                logger.warning(f"Model {model_name} already exists, deleting and recreating...")
                self.sagemaker_client.delete_model(ModelName=model_name)
                return self.create_model(model_name, model_data_url, instance_type)
            raise

    def _get_huggingface_image(self) -> str:
        """Get the HuggingFace inference container image URI."""
        # HuggingFace inference containers by region
        # Using PyTorch 2.0 with Python 3.10
        return (
            f"763104351884.dkr.ecr.{self.region}.amazonaws.com/"
            f"huggingface-pytorch-inference:2.0.0-transformers4.28.1-cpu-py310-ubuntu20.04"
        )

    def create_endpoint_config(
        self,
        config_name: str,
        model_name: str,
        instance_type: str = "ml.m5.large",
        instance_count: int = 1
    ) -> str:
        """
        Create an endpoint configuration.

        Args:
            config_name: Name for the endpoint config
            model_name: Name of the model to use
            instance_type: Instance type
            instance_count: Number of instances

        Returns:
            Endpoint config ARN
        """
        logger.info(f"Creating endpoint config: {config_name}")

        try:
            response = self.sagemaker_client.create_endpoint_config(
                EndpointConfigName=config_name,
                ProductionVariants=[
                    {
                        'VariantName': 'primary',
                        'ModelName': model_name,
                        'InstanceType': instance_type,
                        'InitialInstanceCount': instance_count,
                        'InitialVariantWeight': 1.0
                    }
                ]
            )
            logger.info(f"Endpoint config created: {response['EndpointConfigArn']}")
            return response['EndpointConfigArn']
        except ClientError as e:
            if e.response['Error']['Code'] == 'ValidationException' and 'already exists' in str(e):
                logger.warning(f"Config {config_name} already exists, deleting and recreating...")
                self.sagemaker_client.delete_endpoint_config(EndpointConfigName=config_name)
                return self.create_endpoint_config(config_name, model_name, instance_type, instance_count)
            raise

    def create_or_update_endpoint(
        self,
        endpoint_name: str,
        config_name: str
    ) -> str:
        """
        Create or update a SageMaker endpoint.

        Args:
            endpoint_name: Name for the endpoint
            config_name: Endpoint configuration to use

        Returns:
            Endpoint ARN
        """
        try:
            # Check if endpoint exists
            self.sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
            logger.info(f"Updating existing endpoint: {endpoint_name}")

            response = self.sagemaker_client.update_endpoint(
                EndpointName=endpoint_name,
                EndpointConfigName=config_name
            )
            return response['EndpointArn']

        except ClientError as e:
            if e.response['Error']['Code'] == 'ValidationException':
                logger.info(f"Creating new endpoint: {endpoint_name}")

                response = self.sagemaker_client.create_endpoint(
                    EndpointName=endpoint_name,
                    EndpointConfigName=config_name
                )
                return response['EndpointArn']
            raise

    def wait_for_endpoint(self, endpoint_name: str, timeout: int = 600):
        """
        Wait for endpoint to be in service.

        Args:
            endpoint_name: Name of the endpoint
            timeout: Maximum wait time in seconds
        """
        logger.info(f"Waiting for endpoint {endpoint_name} to be in service...")

        waiter = self.sagemaker_client.get_waiter('endpoint_in_service')
        waiter.wait(
            EndpointName=endpoint_name,
            WaiterConfig={'Delay': 30, 'MaxAttempts': timeout // 30}
        )

        logger.info(f"Endpoint {endpoint_name} is now in service!")

    def deploy(
        self,
        endpoint_name: str,
        instance_type: str = "ml.m5.large",
        instance_count: int = 1,
        wait: bool = True
    ) -> dict:
        """
        Full deployment pipeline.

        Args:
            endpoint_name: Name for the endpoint
            instance_type: Instance type
            instance_count: Number of instances
            wait: Whether to wait for deployment to complete

        Returns:
            Deployment info dict
        """
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        model_name = f"{endpoint_name}-model-{timestamp}"
        config_name = f"{endpoint_name}-config-{timestamp}"

        # Step 1: Package model
        tarball_path = self.package_model()

        # Step 2: Upload to S3
        model_data_url = self.upload_to_s3(tarball_path)

        # Step 3: Create model
        model_arn = self.create_model(model_name, model_data_url, instance_type)

        # Step 4: Create endpoint config
        config_arn = self.create_endpoint_config(
            config_name, model_name, instance_type, instance_count
        )

        # Step 5: Create/update endpoint
        endpoint_arn = self.create_or_update_endpoint(endpoint_name, config_name)

        # Step 6: Wait for deployment (optional)
        if wait:
            self.wait_for_endpoint(endpoint_name)

        # Cleanup local tarball
        if os.path.exists(tarball_path):
            os.remove(tarball_path)

        return {
            'endpoint_name': endpoint_name,
            'endpoint_arn': endpoint_arn,
            'model_name': model_name,
            'model_arn': model_arn,
            'config_name': config_name,
            'config_arn': config_arn,
            'model_data_url': model_data_url
        }

    def invoke_endpoint(
        self,
        endpoint_name: str,
        reviews: list,
        threshold: float = 0.34
    ) -> dict:
        """
        Invoke the deployed endpoint.

        Args:
            endpoint_name: Name of the endpoint
            reviews: List of reviews to classify
            threshold: Classification threshold

        Returns:
            Classification results
        """
        payload = json.dumps({
            'reviews': reviews,
            'threshold': threshold
        })

        logger.info(f"Invoking endpoint {endpoint_name} with {len(reviews)} reviews...")

        response = self.runtime_client.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType='application/json',
            Accept='application/json',
            Body=payload
        )

        result = json.loads(response['Body'].read().decode('utf-8'))
        logger.info(f"Received {result.get('count', 0)} results")

        return result

    def delete_endpoint(self, endpoint_name: str):
        """
        Delete an endpoint and its resources.

        Args:
            endpoint_name: Name of the endpoint to delete
        """
        logger.info(f"Deleting endpoint: {endpoint_name}")

        try:
            # Get endpoint config name
            endpoint_desc = self.sagemaker_client.describe_endpoint(
                EndpointName=endpoint_name
            )
            config_name = endpoint_desc['EndpointConfigName']

            # Delete endpoint
            self.sagemaker_client.delete_endpoint(EndpointName=endpoint_name)
            logger.info("Endpoint deleted")

            # Wait for deletion
            waiter = self.sagemaker_client.get_waiter('endpoint_deleted')
            waiter.wait(EndpointName=endpoint_name)

            # Delete endpoint config
            self.sagemaker_client.delete_endpoint_config(
                EndpointConfigName=config_name
            )
            logger.info("Endpoint config deleted")

        except ClientError as e:
            logger.error(f"Delete failed: {e}")
            raise


def main():
    parser = argparse.ArgumentParser(description='Deploy Review Classifier to SageMaker')
    parser.add_argument(
        '--action',
        choices=['deploy', 'test', 'delete', 'package'],
        default='deploy',
        help='Action to perform'
    )
    parser.add_argument(
        '--endpoint-name',
        default='review-classifier',
        help='Name of the SageMaker endpoint'
    )
    parser.add_argument(
        '--instance-type',
        default='ml.m5.large',
        help='SageMaker instance type'
    )
    parser.add_argument(
        '--instance-count',
        type=int,
        default=1,
        help='Number of instances'
    )
    parser.add_argument(
        '--region',
        default=None,
        help='AWS region'
    )
    parser.add_argument(
        '--role-arn',
        default=None,
        help='SageMaker execution role ARN'
    )
    parser.add_argument(
        '--bucket',
        default=None,
        help='S3 bucket for model artifacts'
    )
    parser.add_argument(
        '--no-wait',
        action='store_true',
        help='Do not wait for deployment to complete'
    )

    args = parser.parse_args()

    deployer = SageMakerDeployer(
        region=args.region,
        role_arn=args.role_arn,
        bucket=args.bucket
    )

    if args.action == 'package':
        # Just package the model
        tarball = deployer.package_model()
        print(f"\nPackage created: {tarball}")

    elif args.action == 'deploy':
        # Full deployment
        if not deployer.role_arn:
            print("\nERROR: SAGEMAKER_ROLE_ARN environment variable or --role-arn required")
            print("Example: export SAGEMAKER_ROLE_ARN=arn:aws:iam::123456789:role/SageMakerRole")
            return

        result = deployer.deploy(
            endpoint_name=args.endpoint_name,
            instance_type=args.instance_type,
            instance_count=args.instance_count,
            wait=not args.no_wait
        )

        print("\n" + "=" * 60)
        print("DEPLOYMENT COMPLETE")
        print("=" * 60)
        print(f"Endpoint Name: {result['endpoint_name']}")
        print(f"Endpoint ARN:  {result['endpoint_arn']}")
        print(f"Model S3 URI:  {result['model_data_url']}")
        print("\nTo invoke the endpoint:")
        print(f"  python deploy.py --action test --endpoint-name {args.endpoint_name}")

    elif args.action == 'test':
        # Test the endpoint
        test_reviews = [
            "Amazing experience! The staff was so friendly and professional.",
            "The salon was spotlessly clean and very relaxing atmosphere.",
            "Quick service, highly recommend this place to everyone!",
            "Nothing special, just an average haircut."
        ]

        result = deployer.invoke_endpoint(args.endpoint_name, test_reviews)

        print("\n" + "=" * 60)
        print("TEST RESULTS")
        print("=" * 60)

        for i, (review, classification) in enumerate(zip(test_reviews, result['results'])):
            print(f"\nReview {i + 1}: {review[:60]}...")
            print(f"  Top Compliment: {classification['top_compliment']}")
            print(f"  All Matches:    {classification['all_compliments']}")
            print(f"  Scores:         {classification['buckets']}")

    elif args.action == 'delete':
        # Delete the endpoint
        deployer.delete_endpoint(args.endpoint_name)
        print(f"\nEndpoint '{args.endpoint_name}' deleted successfully")


if __name__ == '__main__':
    main()

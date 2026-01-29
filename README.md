# Review Compliment Classifier API

A SageMaker-hosted API that classifies beauty/wellness reviews into compliment categories using Sentence-BERT semantic similarity.

---

## Overview

| Property | Value |
|----------|-------|
| **Model** | `all-MiniLM-L6-v2` (Sentence-BERT) |
| **Endpoint Name** | `review-classifier` |
| **Instance Type** | `ml.m5.large` |
| **Latency** | ~50ms single, ~200ms batch (32 reviews) |

---

## Compliment Categories

The classifier detects **8 compliment buckets**:

| Bucket | Description | Keywords Boosted |
|--------|-------------|------------------|
| `recommend` | Customer would recommend the business | recommend, must visit |
| `friendly` | Staff friendliness and warmth | friendly, kind, nice, warm |
| `professional` | Professional service delivery | professional, competent, expert |
| `relaxing` | Relaxing/calming atmosphere | relax, peaceful, zen, calm |
| `clean` | Cleanliness and hygiene | clean, spotless, hygienic |
| `attentive` | Attention to detail and listening | attentive, thorough, listen |
| `talented` | Skill and talent of staff | talent, skillful, gifted |
| `efficient` | Speed and punctuality | efficient, quick, on time |

---

## API Reference

### Endpoint URL

```
https://runtime.sagemaker.{region}.amazonaws.com/endpoints/review-classifier/invocations
```

### Authentication

Use AWS Signature V4 with IAM credentials that have `sagemaker:InvokeEndpoint` permission.

---

## Request Format

### POST `/invocations`

**Content-Type:** `application/json`

#### Single Review

```json
{
  "review": "Amazing haircut, very professional service!"
}
```

#### Batch Reviews (Recommended)

```json
{
  "reviews": [
    "Amazing haircut, very professional service!",
    "The salon was spotlessly clean and so relaxing.",
    "Quick appointment, in and out in 20 minutes.",
    "Nothing special about this place."
  ],
  "threshold": 0.34,
  "batch_size": 32
}
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reviews` | `string[]` | *required* | Array of review texts |
| `review` | `string` | — | Alternative: single review |
| `threshold` | `float` | `0.34` | Minimum score to match a bucket (0.0–1.0) |
| `batch_size` | `int` | `32` | Internal batch size for processing |

---

## Response Format

```json
{
  "results": [
    {
      "buckets": {
        "professional": 0.523,
        "friendly": 0.412
      },
      "top_compliment": "professional",
      "all_compliments": ["professional", "friendly"],
      "num_compliments": 2
    },
    {
      "buckets": {
        "clean": 0.687,
        "relaxing": 0.542
      },
      "top_compliment": "clean",
      "all_compliments": ["clean", "relaxing"],
      "num_compliments": 2
    },
    {
      "buckets": {
        "efficient": 0.623
      },
      "top_compliment": "efficient",
      "all_compliments": ["efficient"],
      "num_compliments": 1
    },
    {
      "buckets": {},
      "top_compliment": null,
      "all_compliments": [],
      "num_compliments": 0
    }
  ],
  "count": 4
}
```

#### Response Fields

| Field | Type | Description |
|-------|------|-------------|
| `results` | `array` | Array of classification results (same order as input) |
| `results[].buckets` | `object` | Matched buckets with scores (only those above threshold) |
| `results[].top_compliment` | `string \| null` | Highest-scoring bucket, or `null` if none matched |
| `results[].all_compliments` | `string[]` | List of all matched bucket names |
| `results[].num_compliments` | `int` | Count of matched buckets |
| `count` | `int` | Total number of results |

---

## Code Examples

### Python (boto3)

```python
import boto3
import json

client = boto3.client('sagemaker-runtime', region_name='eu-west-1')

response = client.invoke_endpoint(
    EndpointName='review-classifier',
    ContentType='application/json',
    Body=json.dumps({
        'reviews': [
            'Great service, very professional!',
            'The place was so clean and relaxing.'
        ]
    })
)

result = json.loads(response['Body'].read())
print(result)
```

### Python (requests + SigV4)

```python
import requests
from requests_aws4auth import AWS4Auth
import boto3

session = boto3.Session()
credentials = session.get_credentials()
auth = AWS4Auth(
    credentials.access_key,
    credentials.secret_key,
    'eu-west-1',
    'sagemaker',
    session_token=credentials.token
)

response = requests.post(
    'https://runtime.sagemaker.eu-west-1.amazonaws.com/endpoints/review-classifier/invocations',
    auth=auth,
    json={'reviews': ['Amazing haircut!']}
)
print(response.json())
```

### cURL

```bash
# Using AWS CLI for signing
aws sagemaker-runtime invoke-endpoint \
  --endpoint-name review-classifier \
  --content-type application/json \
  --body '{"reviews": ["Great service!"]}' \
  --region eu-west-1 \
  output.json

cat output.json
```

### Node.js

```javascript
const { SageMakerRuntimeClient, InvokeEndpointCommand } = require('@aws-sdk/client-sagemaker-runtime');

const client = new SageMakerRuntimeClient({ region: 'eu-west-1' });

async function classifyReviews(reviews) {
  const command = new InvokeEndpointCommand({
    EndpointName: 'review-classifier',
    ContentType: 'application/json',
    Body: JSON.stringify({ reviews })
  });
  
  const response = await client.send(command);
  const body = Buffer.from(response.Body).toString('utf-8');
  return JSON.parse(body);
}

// Usage
classifyReviews(['Great haircut!', 'Very professional'])
  .then(console.log);
```

---

## Error Handling

### HTTP Status Codes

| Code | Meaning |
|------|---------|
| `200` | Success |
| `400` | Bad request (invalid JSON, missing fields) |
| `500` | Server error |
| `503` | Model not ready / unhealthy |

### Error Response Format

```json
{
  "results": [
    {
      "buckets": {},
      "top_compliment": null,
      "all_compliments": [],
      "num_compliments": 0,
      "error": "Invalid or empty review text"
    }
  ],
  "count": 1
}
```

Invalid/empty reviews return a result with `error` field rather than failing the entire batch.

---

## Health Check

### GET `/ping`

Returns endpoint health status.

```json
{
  "status": "healthy",
  "model": "all-MiniLM-L6-v2",
  "device": "cpu",
  "buckets_available": ["recommend", "friendly", "professional", "relaxing", "clean", "attentive", "talented", "efficient"],
  "test_result": { ... }
}
```

---

## Performance Guidelines

| Scenario | Recommendation |
|----------|----------------|
| **Single review** | Direct call, ~50ms |
| **1–100 reviews** | Single batch request |
| **100–1000 reviews** | Single request with `batch_size: 64` |
| **1000+ reviews** | Split into multiple requests of 500 each |
| **Real-time UI** | Keep requests under 50 reviews |

### Throughput

- **Cold start**: ~30 seconds (model loading)
- **Warm requests**: ~5ms per review (batched)
- **Max payload**: 6MB

---

## Threshold Tuning

The `threshold` parameter controls sensitivity:

| Threshold | Effect |
|-----------|--------|
| `0.20` | Very permissive — many false positives |
| `0.34` | **Default** — balanced precision/recall |
| `0.45` | Conservative — fewer but confident matches |
| `0.60` | Very strict — only obvious matches |

**Recommendation**: Start with `0.34`, adjust based on your use case.

---

## File Structure

```
reviews compliments/
├── inference.py      # SageMaker inference handlers (runs on endpoint)
├── config.py         # Configuration and bucket definitions
├── requirements.txt  # Python dependencies
├── deploy.py         # Deployment script (run locally)
├── serve.py          # Local development server
├── Dockerfile        # Custom container (optional)
└── README.md         # This file
```

---

## Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run local server
python serve.py --port 8080

# Test locally
curl -X POST http://localhost:8080/invocations \
  -H "Content-Type: application/json" \
  -d '{"reviews": ["Great service!"]}'
```

---

## Deployment

```bash
# Set AWS credentials
export AWS_REGION=eu-west-1
export SAGEMAKER_ROLE_ARN=arn:aws:iam::ACCOUNT:role/SageMakerExecutionRole

# Deploy
python deploy.py --action deploy --endpoint-name review-classifier

# Test deployed endpoint
python deploy.py --action test --endpoint-name review-classifier

# Delete endpoint
python deploy.py --action delete --endpoint-name review-classifier
```

---

## Modifying Buckets

To add/remove/modify compliment categories, edit `inference.py`:

```python
self.bucket_definitions = {
    'recommend': 'highly recommend must visit...',
    'friendly': 'friendly warm welcoming...',
    # Add new bucket:
    'value': 'good value affordable reasonable price worth money',
}
```

After changes, redeploy the endpoint.

---

## Contact

For issues or questions about this endpoint, contact the Data Science team.

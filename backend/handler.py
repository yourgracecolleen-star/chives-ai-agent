"""AWS Lambda handler for Chives AI Agent using Amazon Bedrock Converse API.

Deploy in ca-central-1 (the project's selected Region).
"""

import json
import os
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

REGION = os.environ.get("AWS_REGION", "ca-central-1")
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "512"))

SYSTEM_PROMPT = (
    "You are Chives AI, a concise, helpful engineering assistant for AWS "
    "(ca-central-1), NumPy, and Qiskit."
)

bedrock = boto3.client(
    "bedrock-runtime",
    region_name=REGION,
    config=Config(retries={"max_attempts": 5, "mode": "adaptive"}),
)

CORS_HEADERS = {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type,Authorization",
    "Access-Control-Allow-Methods": "POST,OPTIONS",
}


def _response(status: int, body: dict) -> dict:
    return {
        "statusCode": status,
        "headers": CORS_HEADERS,
        "body": json.dumps(body),
    }


def lambda_handler(event, context):
    method = (
        event.get("requestContext", {}).get("http", {}).get("method")
        or event.get("httpMethod")
        or "POST"
    )
    if method == "OPTIONS":
        return _response(200, {"ok": True})

    try:
        payload = json.loads(event.get("body") or "{}")
    except json.JSONDecodeError:
        return _response(400, {"error": "Invalid JSON body"})

    prompt = (payload.get("prompt") or "").strip()
    if not prompt:
        return _response(400, {"error": "Missing 'prompt' field"})

    try:
        result = bedrock.converse(
            modelId=MODEL_ID,
            system=[{"text": SYSTEM_PROMPT}],
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": MAX_TOKENS},
        )
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "BedrockError")
        return _response(502, {"error": code, "message": str(exc)})

    output_blocks = (
        result.get("output", {}).get("message", {}).get("content", [])
    )
    reply_text = "".join(
        block.get("text", "") for block in output_blocks if "text" in block
    )
    usage = result.get("usage", {})

    return _response(
        200,
        {
            "reply": reply_text,
            "model": MODEL_ID,
            "usage": {
                "inputTokens": usage.get("inputTokens", 0),
                "outputTokens": usage.get("outputTokens", 0),
                "totalTokens": usage.get("totalTokens", 0),
            },
        },
    )

# Deploy on AWS (example)

This folder has lightweight notes and templates. It is intentionally simple so you can adapt it to your own setup.

## Typical flow
1) Build and push image to ECR
2) Run the API on ECS (Fargate) behind an Application Load Balancer
3) Store `PREDICTIONS_DB_URL` as a secret or task environment variable

## ECR quick steps
- Create an ECR repo (console or CLI)
- Authenticate Docker to ECR
- Build and push

## ECS artifacts
- `ecs_task_definition.sample.json` is a starting point for a single-container service.
- Set CPU and memory based on your model size.
- Mount a model directory in the image, or pull models from S3 at startup if you prefer.

Nothing here is mandatory for local usage.

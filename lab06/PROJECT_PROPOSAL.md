# Individual Project Proposal
## AI-Powered Sports Equipment Recommendation System

**Student Name:** Mohamed Djihed Rezkallah

### 1. Problem

Online stores offer a large variety of sports equipment, making it difficult for customers to find products that match their needs, preferences, and budget.

This project aims to develop an AI-powered recommendation system that suggests relevant sports equipment based on the user's selected sport, budget, preferences, and product features.

The system will focus on sports such as running, football, basketball, fitness, and cycling.

### 2. Dataset

The project will use a sports equipment dataset containing product information such as product names, categories, brands, prices, descriptions, and specifications.

The possibility of combining product information from different online retailers will also be investigated to support product comparison.

The final dataset source will be selected during implementation.

### 3. Recommendation Approach

The project will investigate content-based recommendation techniques.

The system will compare product features with the user's requirements and rank products according to their relevance.

### 4. Success Metrics

The recommendation system will be evaluated using:

- **Precision@K:** Measures how many recommended products are relevant.
- **Recall@K:** Measures how many relevant products are successfully recommended.
- **NDCG@K:** Evaluates the quality and ranking of recommendations.
- **Inference Latency:** Measures the time required to generate recommendations.

### 5. Deployment Constraints

The final model should satisfy the following requirements:

- Inference latency: ≤ 50 ms.
- Model size: ≤ 5 MB.

### 6. Planned Optimization

The project will investigate model optimization techniques, including:

- **Quantization:** Reduces model precision to decrease model size and potentially improve inference speed.
- **Pruning:** Removes less important model parameters to create a smaller model.
- **Knowledge Distillation:** Optionally transfers knowledge from a larger model to a smaller one.

The optimized model will be compared with the original model in terms of recommendation quality, model size, and inference latency.

### 7. Expected Outcome

The expected outcome is a working sports equipment recommendation prototype that allows users to select a sport, enter their budget and preferences, and receive relevant product recommendations.

The project will demonstrate the relationship between recommendation quality, model efficiency, and deployment performance.
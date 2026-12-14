from locust import HttpUser, task, between


# A valid 28x28 normalized test image
IMAGE = [[0.0 for _ in range(28)] for _ in range(28)]


class PredictionUser(HttpUser):
    wait_time = between(0.5, 1.5)

    @task
    def predict_image(self):
        self.client.post(
            "/predict",
            json={"image": IMAGE},
            name="/predict"
        )
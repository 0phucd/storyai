import time
import requests
import json

LOKI_URL = "https://dtest-ai.staging.obs.bfcplatform.vn/loki/api/v1/push"
BEARER_TOKEN = "cb3bda1c1779948023eb7bbd634dac63afe7f2d4"

def send_log_to_loki(message: str, labels: dict):
    timestamp_ns = int(time.time() * 1e9)
    log_entry = {
        "streams": [
            {
                "stream": labels,
                "values": [
                    [str(timestamp_ns), message]
                ]
            }
        ]
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {BEARER_TOKEN}"
    }

    try:
        response = requests.post(
            LOKI_URL,
            data=json.dumps(log_entry),
            headers=headers,
            timeout=5,
        )

        if response.status_code != 204:
            print(f"Failed to push log to Loki: {response.status_code} {response.text}")
            # Add fallback logging to file if Loki fails
            with open("failed_logs.txt", "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {message} - Labels: {labels}\n")
        else:
            print("✅ Log sent to Loki")
            
    except Exception as e:
        print(f"Error sending log to Loki: {str(e)}")
        # Fallback logging to file
        with open("failed_logs.txt", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {message} - Labels: {labels} - Error: {str(e)}\n")

# Example usage
if __name__ == "__main__":
    send_log_to_loki(
        "This is a test log message",
        {"job": "test-job", "env": "production"}
    )
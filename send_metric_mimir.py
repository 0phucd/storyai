import time
import random
import requests
import snappy
from prometheus_client import CollectorRegistry, Gauge
from remote_pb2 import WriteRequest, TimeSeries, Sample, Label

# Cấu hình Mimir
MIMIR_URL = "https://dtest-ai.staging.obs.bfcplatform.vn/api/v1/push"
BEARER_TOKEN = "25f2291fd56769c5be1d269dfc1c28f9b56aaed1"

# Tạo metric
registry = CollectorRegistry()
metric = Gauge('api_response_time', 'API response time in seconds',
               ['endpoint', 'method', 'service'], registry=registry)

def generate_remote_write_payload():
    """Tạo payload dạng Protobuf cho remote_write"""
    write_request = WriteRequest()

    for collected_metric in registry.collect():
        for sample_data in collected_metric.samples:
            ts = TimeSeries()
            
            # Thêm label metric name
            ts.labels.append(Label(name="__name__", value=sample_data.name))

            # Thêm các labels khác
            for k, v in sample_data.labels.items():
                ts.labels.append(Label(name=k, value=v))

            # Thêm sample value và timestamp (millisecond)
            ts.samples.append(Sample(
                value=sample_data.value,
                timestamp=int(time.time() * 1000)
            ))

            write_request.timeseries.append(ts)

    return snappy.compress(write_request.SerializeToString())

def send_metric():
    # Random value
    value = round(random.uniform(0.1, 2.0), 3)

    # Gán giá trị
    metric.labels(
        endpoint='/api/timeline',
        method='POST',
        service='ai_k14_bigstory'
    ).set(value)

    # Gửi request
    payload = generate_remote_write_payload()
    headers = {
        'Authorization': f'Bearer {BEARER_TOKEN}',
        'Content-Encoding': 'snappy',
        'Content-Type': 'application/x-protobuf',
        'X-Prometheus-Remote-Write-Version': '0.1.0',
    }

    response = requests.post(MIMIR_URL, data=payload, headers=headers, verify=False)

    if response.status_code in [200, 204]:
        print(f"✅ Sent metric: api_response_time = {value}")
    else:
        print(f"❌ Error: {response.status_code} - {response.text}")

if __name__ == "__main__":
    print("Bắt đầu gửi metrics...")
    try:
        while True:
            send_metric()
            time.sleep(5)
    except KeyboardInterrupt:
        print("⛔ Đã dừng gửi.")

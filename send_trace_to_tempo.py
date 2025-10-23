import math
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.resources import Resource
import grpc

# 🔐 Bearer token
BEARER_TOKEN = "493cbddd364096178057fa0d6e38dca567f74b1b"

# Setup tracer with service name
resource = Resource.create({"service.name": "big_story_Ai"})
trace.set_tracer_provider(TracerProvider(resource=resource))
tracer = trace.get_tracer(__name__)

# 🔧 gRPC call credentials to inject Bearer token
def metadata_callback(context, callback):
    callback([("authorization", f"Bearer {BEARER_TOKEN}")], None)

credentials = grpc.composite_channel_credentials(
    grpc.ssl_channel_credentials(),                  # TLS encryption
    grpc.metadata_call_credentials(metadata_callback)  # Inject headers
)

# Configure OTLP gRPC exporter with custom credentials
otlp_exporter = OTLPSpanExporter(
    endpoint="https://dtest-ai.staging.obs.bfcplatform.vn/v1/traces",
    credentials=credentials
)

# Add span processor
span_processor = BatchSpanProcessor(otlp_exporter)
trace.get_tracer_provider().add_span_processor(span_processor)

# Quadratic solver with trace
def solve_quadratic(a: float, b: float, c: float):
    with tracer.start_as_current_span("solve_quadratic"):
        discriminant = b**2 - 4 * a * c
        if discriminant < 0:
            return "No real roots"
        elif discriminant == 0:
            x = -b / (2 * a)
            return f"One root: {x}"
        else:
            sqrt_disc = math.sqrt(discriminant)
            x1 = (-b + sqrt_disc) / (2 * a)
            x2 = (-b - sqrt_disc) / (2 * a)
            return f"Two roots: {x1} and {x2}"

# Run with tracing
if __name__ == "__main__":
    print(solve_quadratic(1, -3, 2))
    print(solve_quadratic(1, 2, 1))
    print(solve_quadratic(1, 1, 1))


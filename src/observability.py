"""Трейсы OpenTelemetry и метрики Prometheus."""
import os
import time

from langchain_core.runnables import RunnableConfig
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import Counter, Histogram

provider = TracerProvider(resource=Resource.create({"service.name": "vetai"}))
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(
    endpoint=os.getenv("OTLP_URL", "http://localhost:4318/v1/traces"))))
tracer = provider.get_tracer("vetai")

BUCKETS = (0.1, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300)
REQUESTS = Counter("vetai_requests_total", "Запросы", ["outcome"])
REQUEST_TIME = Histogram("vetai_request_seconds", "Время ответа", buckets=BUCKETS)
NODE_TIME = Histogram("vetai_node_seconds", "Время шага", ["node"], buckets=BUCKETS)
TOKENS = Counter("vetai_tokens_total", "Токены модели", ["type"])
SPEED = Histogram("vetai_tokens_per_second", "Скорость генерации",
                  buckets=(1, 5, 10, 15, 20, 30, 50, 100, 200))


def traced(node):
    """Оборачивает шаг агента: спан в Jaeger и время в Prometheus."""
    def run(state, config: RunnableConfig):
        parent = config.get("configurable", {}).get("trace")
        start = time.perf_counter()
        with tracer.start_as_current_span(node.__name__, context=parent) as span:
            result = node(state)
            # текст вопроса в трейсы не пишем: там могут быть персональные данные
            for key in ("role", "urgent", "blocked", "attempts"):
                if key in result:
                    span.set_attribute("vetai." + key, result[key])
            for key in ("candidates", "context", "facts"):
                if key in result:
                    span.set_attribute(f"vetai.{key}_count", len(result[key]))
        NODE_TIME.labels(node.__name__).observe(time.perf_counter() - start)
        return result
    return run


def record_tokens(usage, seconds):
    if not usage:
        return
    TOKENS.labels("prompt").inc(usage.prompt_tokens)
    TOKENS.labels("completion").inc(usage.completion_tokens)
    speed = usage.completion_tokens / max(seconds, 0.001)
    SPEED.observe(speed)
    span = trace.get_current_span()
    span.set_attribute("llm.prompt_tokens", usage.prompt_tokens)
    span.set_attribute("llm.completion_tokens", usage.completion_tokens)
    span.set_attribute("llm.tokens_per_second", round(speed, 1))

"""Run monitoring scenarios, serve the results and expose F1 to Prometheus."""

from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Gauge, generate_latest
from sklearn.metrics import f1_score

from monitoring.checks import evaluate_batch
from monitoring.model import Scenario, fit_model, load_data, predict_batch, prepare_batch, split_data

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
F1_DROP_LIMIT = 0.10

registry = CollectorRegistry()
current_f1 = Gauge("model_f1_score", "F1 for class D in the latest batch", registry=registry)
f1_threshold = Gauge("model_f1_threshold", "F1 alert threshold for class D", registry=registry)
templates = Jinja2Templates(directory=ROOT / "monitoring" / "templates")


class Monitor:
    def __init__(self) -> None:
        OUTPUTS.mkdir(exist_ok=True)
        data = load_data(ROOT / "data" / "train.csv")
        train, reference, self.current = split_data(data)
        self.model = fit_model(train)
        self.reference = predict_batch(self.model, reference)

        self.reference_f1 = f1_score(
            self.reference["Status"], self.reference["prediction"], pos_label="D"
        )
        self.threshold = max(0.0, self.reference_f1 - F1_DROP_LIMIT)
        f1_threshold.set(self.threshold)
        self.results = {}
        self.lock = Lock()
        self.latest = self.run("normal")

    def run(self, scenario: Scenario) -> dict:
        with self.lock:
            batch = prepare_batch(self.model, self.current, scenario)
            report_name = f"{scenario}.html"
            result = evaluate_batch(self.reference, batch, OUTPUTS / report_name)
            result["scenario"] = scenario
            result["report"] = f"/reports/{report_name}"
            result["reference_f1"] = self.reference_f1
            result["f1_threshold"] = self.threshold

            self.results[scenario] = result
            self.latest = result
            current_f1.set(result["f1"])
            return result


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.monitor = Monitor()
    yield


app = FastAPI(title="ML Monitoring Demo", lifespan=lifespan)
app.mount("/reports", StaticFiles(directory=OUTPUTS, check_dir=False), name="reports")


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    return RedirectResponse("/fairness")


@app.get("/status")
def status(request: Request) -> dict:
    return request.app.state.monitor.latest


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.post("/scenarios/{scenario}")
def run_scenario(scenario: Scenario, request: Request) -> dict:
    return request.app.state.monitor.run(scenario)


@app.get("/fairness", include_in_schema=False)
def fairness(request: Request):
    results = request.app.state.monitor.results
    return templates.TemplateResponse(
        request=request,
        name="fairness.html",
        context={
            "normal": results["normal"]["fairness"],
            "bias": results.get("bias", {}).get("fairness"),
        },
    )

"""Scenario runs and job polling."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict

from cvia.api.common import busy_guard, check_id, ctx_of, model_response, models_response, submit_job
from cvia.api.errors import ApiError, not_found
from cvia.pipeline import SCENARIO_STEPS, SCENARIOS, ScenarioInputError, scenario_job, validate_request

router = APIRouter(prefix="/api", tags=["runs"])


class ScenarioRunBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int | None = None
    n_per_contributor: int | None = None


@router.post("/scenarios/{scenario}/run", status_code=202)
def run_scenario_endpoint(scenario: str, request: Request, body: ScenarioRunBody | None = None) -> Response:
    ctx = ctx_of(request)
    if scenario not in SCENARIOS:
        raise not_found(f"unknown scenario {scenario[:40]!r}; expected one of {', '.join(SCENARIOS)}")
    body = body or ScenarioRunBody()
    try:
        validate_request(scenario, body.seed, body.n_per_contributor, ctx.is_public)
    except ScenarioInputError as e:
        raise ApiError(422, "validation_error", str(e)) from None
    busy_guard(ctx)
    fn, _run_id = scenario_job(ctx, scenario, body.seed, body.n_per_contributor)
    return submit_job(ctx, "scenario", fn, SCENARIO_STEPS)


@router.get("/jobs/{job_id}")
def get_job(job_id: str, request: Request) -> Response:
    st = ctx_of(request).jobs.get(check_id(job_id, "job"))
    if st is None:
        raise not_found("unknown job id (jobs are kept in memory; the last 50 are retained)")
    return model_response(st)


@router.get("/jobs")
def list_jobs(request: Request) -> Response:
    return models_response(ctx_of(request).jobs.list())


@router.get("/runs")
def list_runs(request: Request) -> Response:
    return models_response(ctx_of(request).store.values("runs"))


@router.get("/runs/latest")
def latest_run(request: Request) -> Response:
    """The newest *completed* run (a run still in progress is reported by its job and by ``/api/runs``)."""
    for run in ctx_of(request).store.values("runs"):
        if run.status == "done":
            return model_response(run)
    raise not_found("no completed run yet - run the clean or attack scenario")


@router.get("/runs/{run_id}")
def get_run(run_id: str, request: Request) -> Response:
    run = ctx_of(request).store.get("runs", check_id(run_id, "run"))
    if run is None:
        raise not_found("unknown run id")
    return model_response(run)

"""Arcane mode API routes."""

import asyncio

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()


class ArcaneStartRequest(BaseModel):
    """Request to start Arcane mode."""
    task: str
    max_iterations: int = 50
    max_cost: float = 10.0
    feedback_commands: list[str] = ["npm test"]


# Finished jobs are kept for status reads, but the store must not grow
# without bound for the life of the process.
_MAX_RETAINED_JOBS = 100


class ArcaneJob:
    """In-memory storage for Arcane jobs (simple implementation)."""
    jobs: dict = {}
    tasks: dict = {}

    @classmethod
    def prune(cls) -> None:
        finished = [
            job_id
            for job_id, job in cls.jobs.items()
            if job.get("status") in ("completed", "failed", "stopped")
        ]
        excess = len(cls.jobs) - _MAX_RETAINED_JOBS
        for job_id in finished[: max(0, excess)]:
            cls.jobs.pop(job_id, None)
            cls.tasks.pop(job_id, None)


@router.post("/arcane/start")
async def start_arcane(request: ArcaneStartRequest):
    """Start Arcane autonomous mode."""
    import uuid
    from datetime import datetime

    job_id = str(uuid.uuid4())[:8]

    # Store job info
    ArcaneJob.jobs[job_id] = {
        "id": job_id,
        "task": request.task,
        "status": "starting",
        "started_at": datetime.now().isoformat(),
        "max_iterations": request.max_iterations,
        "max_cost": request.max_cost,
        "feedback_commands": request.feedback_commands,
        "current_iteration": 0,
        "result": None,
        "error": None,
    }

    # Start background task (in real impl, would use BackgroundAgentManager)
    async def run_arcane_task():
        try:
            ArcaneJob.jobs[job_id]["status"] = "running"

            # Import and run Arcane mode
            from unboundcode.agent import AgentLoop, ArcaneMode
            from unboundcode.onboarding import ensure_configured, get_provider_api_key

            # Get provider config
            config = ensure_configured()
            use_provider = config.get("default_provider", "gemini")
            provider_config = config.get("providers", {}).get(use_provider, {})
            use_model = provider_config.get("model")

            # Pass the key in the request config; never process-wide env.
            api_key = get_provider_api_key(use_provider)

            # Create provider and agent
            from unboundcode.providers.llm import Provider as LLMProvider
            llm_provider = LLMProvider(use_provider)
            if api_key:
                llm_provider.config.api_key = api_key
            if use_model:
                llm_provider.config.model = use_model

            from unboundcode.web.routes.chat import _role_models

            agent = AgentLoop(
                provider=llm_provider, interactive=False, role_models=_role_models()
            )
            # Arcane runs as a background web job; only ASK decisions are
            # auto-approved. Policy denials remain final.
            agent.approval_context.auto_approve_ask = True
            arcane_mode = ArcaneMode(
                agent_loop=agent,
                feedback_commands=request.feedback_commands,
                max_iterations=request.max_iterations,
                max_cost=request.max_cost,
            )

            try:
                result = await arcane_mode.run(request.task)
            finally:
                agent.close()

            ArcaneJob.jobs[job_id]["status"] = "completed" if result.success else "failed"
            ArcaneJob.jobs[job_id]["result"] = {
                "success": result.success,
                "iterations": result.iterations,
                "total_cost": result.total_cost,
                "error": result.error,
            }

        except Exception as e:
            ArcaneJob.jobs[job_id]["status"] = "failed"
            ArcaneJob.jobs[job_id]["error"] = str(e)

    # Start in background; keep the handle so stop can cancel the run.
    ArcaneJob.tasks[job_id] = asyncio.create_task(run_arcane_task())
    ArcaneJob.prune()

    return {
        "success": True,
        "job_id": job_id,
        "message": f"Arcane mode started for task: {request.task[:50]}...",
    }


@router.get("/arcane/status/{job_id}")
async def get_arcane_status(job_id: str):
    """Get Arcane job status."""
    if job_id not in ArcaneJob.jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

    return ArcaneJob.jobs[job_id]


@router.get("/arcane/jobs")
async def list_arcane_jobs():
    """List all Arcane jobs."""
    return {"jobs": list(ArcaneJob.jobs.values())}


@router.post("/arcane/stop/{job_id}")
async def stop_arcane(job_id: str):
    """Stop a running Arcane job."""
    if job_id not in ArcaneJob.jobs:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

    job = ArcaneJob.jobs[job_id]
    if job["status"] in ("starting", "running"):
        task = ArcaneJob.tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
        job["status"] = "stopped"
        return {"success": True, "message": f"Job {job_id} stop requested"}
    else:
        return {
            "success": False,
            "message": f"Job {job_id} is not running (status: {job['status']})",
        }

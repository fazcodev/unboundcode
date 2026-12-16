"""Background jobs API routes."""

import re
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _job_file(job_id: str) -> Path:
    """Resolve a job file inside the jobs dir (N10: no traversal)."""

    if not _JOB_ID_RE.match(job_id or ""):
        raise HTTPException(status_code=400, detail="Invalid job id")
    jobs_dir = (Path.home() / ".unboundcode" / "background_jobs").resolve()
    job_file = (jobs_dir / f"{job_id}.json").resolve()
    if jobs_dir not in job_file.parents:
        raise HTTPException(status_code=400, detail="Invalid job id")
    return job_file


class JobCreateRequest(BaseModel):
    """Request to create a background job."""
    task: str


@router.get("/jobs")
async def list_jobs(limit: int = 20):
    """List background jobs."""
    from unboundcode.agent.background import BackgroundAgentManager
    
    manager = BackgroundAgentManager()
    jobs = manager.list_jobs(limit=limit)
    
    return {
        "jobs": [
            {
                "job_id": job.job_id,
                "task": job.task,
                "status": job.status,
                "started_at": job.started_at.isoformat() if job.started_at else None,
                "completed_at": job.completed_at.isoformat() if job.completed_at else None,
                "result": job.result[:500] if job.result else None,
                "error": job.error,
            }
            for job in jobs
        ]
    }


@router.get("/jobs/{job_id}")
async def get_job(job_id: str):
    """Get a specific job by ID."""
    from unboundcode.agent.background import BackgroundAgentManager
    
    manager = BackgroundAgentManager()
    try:
        job = manager.get_job_status(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid job id")
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return {
        "job_id": job.job_id,
        "task": job.task,
        "status": job.status,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        "result": job.result,
        "error": job.error,
    }


@router.post("/jobs")
async def create_job(request: JobCreateRequest):
    """Create a new background job."""
    from unboundcode.agent.background import BackgroundAgentManager
    
    manager = BackgroundAgentManager()
    job_id = manager.start_background_task(request.task)
    
    return {
        "success": True,
        "job_id": job_id,
        "message": f"Background job started: {job_id}"
    }


@router.delete("/jobs/{job_id}")
async def cancel_job(job_id: str):
    """Cancel a running job (mark as cancelled)."""
    import json

    job_file = _job_file(job_id)
    
    if not job_file.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    
    try:
        with open(job_file, "r+") as f:
            data = json.load(f)
            if data["status"] == "running":
                data["status"] = "cancelled"
                data["error"] = "Cancelled by user"
                f.seek(0)
                json.dump(data, f, indent=2)
                f.truncate()
                return {"success": True, "message": "Job cancelled"}
            else:
                return {"success": False, "message": f"Job is already {data['status']}"}
    except Exception as e:
        from unboundcode.memstore.secrets import redact

        raise HTTPException(status_code=500, detail=redact(str(e)))

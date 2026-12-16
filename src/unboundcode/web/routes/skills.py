"""Skills API routes."""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()


def _safe_text(value: object) -> str:
    """Escape control/bidi characters in skill text shown in the dashboard."""

    from unboundcode.display_safety import escape_display

    return escape_display(str(value or ""))


@router.get("/skills")
async def list_skills():
    """List available skills."""
    from unboundcode.skills import SkillsEngine

    engine = SkillsEngine()
    skills = engine.load_skills()

    return {
        "skills": [
            {
                "name": _safe_text(name),
                "description": _safe_text(skill.description),
                "steps": len(skill.steps),
                "steps_preview": [
                    (_safe_text(getattr(s, "description", "step"))[:120] + (
                        f" \u2014 {_safe_text(getattr(s, 'command', ''))[:200]}"
                        if getattr(s, "command", None)
                        else ""
                    ))
                    for s in skill.steps[:3]
                ],
            }
            for name, skill in skills.items()
        ]
    }


@router.get("/skills/{name}")
async def get_skill(name: str):
    """Get details about a specific skill."""
    from unboundcode.skills import SkillsEngine

    engine = SkillsEngine()
    skill = engine.get_skill(name)

    if not skill:
        raise HTTPException(
            status_code=404, detail=f"Skill '{name}' not found")

    return {
        "name": _safe_text(skill.name),
        "description": _safe_text(skill.description),
        "steps": [
            {
                "description": _safe_text(getattr(s, "description", "step")),
                "command": (
                    _safe_text(getattr(s, "command"))
                    if getattr(s, "command", None)
                    else None
                ),
            }
            for s in skill.steps
        ],
    }


class RunSkillRequest(BaseModel):
    """Request to run a skill."""
    variables: dict = {}


@router.post("/skills/{name}/run")
async def run_skill(name: str, request: RunSkillRequest = None):
    """Run a skill by name."""
    from unboundcode.skills import SkillsEngine
    from unboundcode.agent import AgentLoop
    from unboundcode.onboarding import ensure_configured, get_provider_api_key
    from unboundcode.folder_trust import is_folder_trusted

    # C2 step 4: dashboard skill runs require a trusted folder.
    if not is_folder_trusted(Path.cwd()):
        raise HTTPException(
            status_code=403,
            detail="Trust this folder before running skills from the dashboard",
        )

    engine = SkillsEngine()
    skill = engine.get_skill(name)

    if not skill:
        raise HTTPException(
            status_code=404, detail=f"Skill '{name}' not found")

    # Generate prompt for the skill
    prompt = engine.generate_skill_prompt(skill)

    try:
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
        # Web skill runs have no terminal prompt; only ASK decisions are
        # auto-approved. Policy denials remain final.
        agent.approval_context.auto_approve_ask = True
        try:
            response = await agent.run(prompt)
        finally:
            agent.close()

        return {
            "success": True,
            "skill": name,
            "response": response,
        }
    except Exception as e:
        from unboundcode.memstore.secrets import redact

        raise HTTPException(status_code=500, detail=redact(str(e)))


class CreateSkillRequest(BaseModel):
    """Request to create a new skill."""
    name: str
    description: str = ""


@router.post("/skills/create")
async def create_skill(request: CreateSkillRequest):
    """Create a new skill template."""
    import re

    from unboundcode.skills import create_skill_template

    name = request.name.strip() if request.name else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise HTTPException(
            status_code=400,
            detail=(
                "Skill name must be 1-64 characters of letters, numbers, "
                "underscore, or hyphen"
            ),
        )

    skills_dir = Path.home() / ".unboundcode" / "skills"
    skill_path = skills_dir / f"{name}.yaml"
    root = skills_dir.resolve()
    try:
        skill_path.resolve().relative_to(root)
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail="Invalid skill path") from error

    if skill_path.exists():
        raise HTTPException(
            status_code=400, detail=f"Skill '{request.name}' already exists")

    create_skill_template(name, skill_path)

    return {
        "success": True,
        "message": f"Skill '{name}' created",
        "path": str(skill_path),
    }

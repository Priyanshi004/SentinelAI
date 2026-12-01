
"""
SentinelAI - Main FastAPI Application
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.api.prediction import router as prediction_router
from app.api.traffic import router as traffic_router
from app.services.model_service import model_service


# Rate limiter: 100 requests per minute per client IP.
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=["100/minute"],
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ML model when the application starts."""
    print("\nStarting SentinelAI backend...")

    try:
        model_service.load_model()
        print("SentinelAI backend is ready.")
        yield
    finally:
        print("\nShutting down SentinelAI backend...")


app = FastAPI(
    title="SentinelAI API",
    description=(
        "AI-powered cybersecurity threat detection "
        "and network traffic classification system."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# Rate-limit configuration.
app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler,
)


# Custom validation handler.
# Excludes raw input values because they may contain NaN or Infinity,
# which cannot be serialized into a valid JSON response.
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    safe_errors = []

    for error in exc.errors():
        safe_errors.append({
            "type": error.get("type", "validation_error"),
            "loc": list(error.get("loc", [])),
            "msg": error.get("msg", "Invalid request."),
        })

    return JSONResponse(
        status_code=422,
        content={"detail": safe_errors},
    )


# CORS configuration.
# CORS configuration.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://sentinel-ai-orcin-eta.vercel.app",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)


# Register API routes.
app.include_router(prediction_router)
app.include_router(traffic_router)


@app.get("/")
def root():
    return {
        "message": "Welcome to SentinelAI API",
        "status": "running",
        "version": "1.0.0",
    }


@app.get("/health")
def health_check():
    if not model_service.is_loaded():
        raise HTTPException(
            status_code=503,
            detail="ML model is not loaded.",
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "model": "SentinelAI Random Forest",
        "features_expected": len(
            model_service.get_feature_columns()
        ),
    }

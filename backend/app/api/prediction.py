"""
SentinelAI - Prediction API

Endpoint:
POST /api/predict
"""

from fastapi import APIRouter, HTTPException, Request, status
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.schemas.prediction import (
    PredictionRequest,
    PredictionResponse,
)

from app.services.model_service import model_service


router = APIRouter(
    prefix="/api",
    tags=["Prediction"],
)

limiter = Limiter(key_func=get_remote_address)


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
)
@limiter.limit("20/minute")
def predict_network_traffic(
    request: Request,
    prediction_request: PredictionRequest,
):
    """
    Analyze network-flow features and classify traffic
    as BENIGN or ATTACK.

    Rate limit: 20 requests per minute per client IP.
    """

    try:
        result = model_service.predict(
            prediction_request.features
        )

        return PredictionResponse(**result)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed due to an internal server error.",
        ) from exc
import hmac
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from knowledge_service.errors import ServiceError
from knowledge_service.provider import ModelProvider
from knowledge_service.schemas import ErrorResponse, RetrievalRequest, RetrievalResponse
from knowledge_service.service import RetrievalService
from knowledge_service.settings import Settings

logger = logging.getLogger(__name__)


def create_app(settings=None, provider=None):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        if not settings.dify_api_key or settings.dify_api_key in {
            "your_dify_secret_key",
            "your_secret_key_for_dify_here",
            "replace-with-your-own-long-random-secret",
        }:
            raise ValueError(
                "Set DIFY_API_KEY to a non-placeholder secret before starting the server"
            )
        active_provider = provider or ModelProvider(settings)
        app.state.service = RetrievalService(settings, active_provider)
        try:
            yield
        finally:
            if provider is None:
                active_provider.close()

    app = FastAPI(title="Dify Document Knowledge API", version="2.0.0", lifespan=lifespan)

    @app.exception_handler(ServiceError)
    async def service_error(request, exc):
        return JSONResponse(
            status_code=exc.status, content={"error_code": exc.code, "error_msg": str(exc)}
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Do not echo request bodies or credentials into errors.
        messages = [f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in exc.errors()]
        return JSONResponse(
            status_code=422, content={"error_code": 1003, "error_msg": "; ".join(messages)}
        )

    @app.exception_handler(Exception)
    async def unexpected_error(request, exc):
        logger.error("Unexpected retrieval error (%s)", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"error_code": 5000, "error_msg": "Internal service error. Check server logs."},
        )

    def authenticate(request: Request):
        parts = request.headers.get("Authorization", "").split()
        if len(parts) != 2 or parts[0].lower() != "bearer":
            raise ServiceError(
                401, 1001, "Invalid Authorization header format. Expected 'Bearer <api-key>'."
            )
        if not hmac.compare_digest(parts[1].encode(), settings.dify_api_key.encode()):
            raise ServiceError(403, 1002, "Authorization failed. Please check your API key.")

    errors = {code: {"model": ErrorResponse} for code in (401, 403, 404, 422, 500, 502, 503)}

    @app.post(
        "/retrieval",
        response_model=RetrievalResponse,
        responses=errors,
        dependencies=[Depends(authenticate)],
    )
    def retrieval(body: RetrievalRequest, request: Request):
        # FastAPI runs synchronous endpoints in its thread pool, keeping the event loop free.
        return request.app.state.service.retrieve(body)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = Settings.from_env()
    uvicorn.run(app, host=config.host, port=config.port)

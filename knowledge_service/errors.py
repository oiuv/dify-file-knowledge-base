class ServiceError(Exception):
    def __init__(self, status: int, code: int, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


class ProviderError(ServiceError):
    def __init__(self, message="Model service failed. Check model configuration and server logs."):
        super().__init__(502, 3001, message)

"""
"""

from typing import TypedDict

from typing_extensions import NotRequired


class ZeroGPUError(TypedDict):
    title: str
    message: str
    worker_traceback: NotRequired[str]


class ZeroGPUErrorResponse(TypedDict):
    detail: ZeroGPUError


# Only for Gradio compat mode
class _ExceptionBase(Exception):
    pass


class ZeroGPUException(_ExceptionBase):
    default_title = "ZeroGPU error"

    def __init__(self, message: str):
        Exception.__init__(self, message)
        detail = ZeroGPUError(title=self.default_title, message=message)
        self.error = ZeroGPUErrorResponse(detail=detail)


class ZeroGPUClientError(ZeroGPUException):
    default_title = "ZeroGPU client error"


class ZeroGPUQuotaExceeded(ZeroGPUClientError):
    default_title = "ZeroGPU quota exceeded"


class ZeroGPUPendingCreditsExceeded(ZeroGPUClientError):
    default_title = "ZeroGPU pending credits exceeded"


class ZeroGPUIllegalDuration(ZeroGPUClientError):
    default_title = "ZeroGPU illegal duration"


class ZeroGPUQueueTimeout(ZeroGPUClientError):
    default_title = "ZeroGPU queue timeout"


class ZeroGPUWorkerError(ZeroGPUException):
    default_title = "ZeroGPU worker error"


class ZeroGPUTaskException(ZeroGPUWorkerError):
    def __init__(self, message: str, worker: tuple[Exception, str] | None = None):
        super().__init__(message)
        self.worker_exception: Exception | None = None
        if worker is not None:
            self.worker_exception, worker_traceback = worker
            self.error['detail']['worker_traceback'] = worker_traceback


class ZeroGPUTaskAborted(ZeroGPUWorkerError):
    pass

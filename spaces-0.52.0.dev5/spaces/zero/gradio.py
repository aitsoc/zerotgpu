"""
"""
import inspect
import os
from functools import wraps
from typing import Any
from typing import Literal
from typing import cast

import gradio as gr
from fastapi import FastAPI
from gradio import http_server
from gradio import routes
from gradio.context import LocalContext
from gradio.helpers import TrackedIterable
from gradio.queueing import Queue
from gradio.routes import App

from ..utils import create_thread_daemon
from ..utils import SimpleQueue
from .context import ZeroGPUContext
from .context import ZeroGPULog
from .errors import ZeroGPUException
from .errors import ZeroGPUErrorResponse
from .errors import ZeroGPUTaskException
from .lifecycle import zerogpu_mode_enabled
from .lifecycle import zerogpu_startup
from .middleware import ASGIScope
from .middleware import get_server_ports
from .middleware import ZeroGPUMiddleware


orig_create_app = App.create_app
orig_mount_gradio_app = gr.mount_gradio_app
orig_start_server = http_server.start_server
orig_queue_start = Queue.start
orig_queue_methods: dict[str, Any] = {
    'set_progress': Queue.set_progress,
    'log_message': Queue.log_message,
}


try:
    Success = gr.Success # pyright: ignore[reportAttributeAccessIssue] (Gradio<5.10)
except AttributeError: # pragma: no cover
    Success = gr.Info


def info(title: str, message: str, level: Literal['success', 'info', 'warning'] = 'info'): # pragma: no cover
    params = inspect.signature(gr.Info).parameters
    kwargs: dict[str, Any] = {}
    if 'title' in params:
        kwargs = {**kwargs, 'title': title}
    match level:
        case 'info':
            return gr.Info(message, **kwargs)
        case 'success':
            return Success(message, **kwargs)
        case 'warning':
            return gr.Warning(message, **kwargs)


def error(title: str, message: str): # pragma: no cover
    params = inspect.signature(gr.Error).parameters
    kwargs: dict[str, Any] = {}
    if 'title' in params:
        kwargs = {**kwargs, 'title': title}
    if 'print_exception' in params:
        kwargs = {**kwargs, 'print_exception': False}
    return gr.Error(message, **kwargs)


def log_emitter(log: ZeroGPULog): # pragma: no cover
    return info(
        title=log['title'],
        message=log['message'],
        level=log['level'],
    )


class ErrorProxy(gr.Error):
    error: ZeroGPUErrorResponse

    @property
    def _gradio_error(self):
        match self:
            case ZeroGPUTaskException(worker_exception=gr.Error() as exc): # pyright: ignore[reportUnnecessaryComparison] (Dynamic inheritance)
                return exc
            case _:
                detail = self.error['detail']
                return error(detail['title'], detail['message'])

    @property
    def message(self):
        return self._gradio_error.message

    @property
    def title(self):
        return self._gradio_error.title

    @property
    def duration(self):
        return self._gradio_error.duration

    @property
    def visible(self):
        return self._gradio_error.visible

    @property
    def print_exception(self):
        return False

    def __str__(self):
        return str(self._gradio_error)


class WorkerContextualizer:
    def __init__(self):
        self.event_id = LocalContext.event_id.get(None)
        self.in_event_listener = LocalContext.in_event_listener.get(False)
        self.progress = LocalContext.progress.get(None)
    def __call__(self):
        LocalContext.event_id.set(self.event_id)
        LocalContext.in_event_listener.set(self.in_event_listener)
        LocalContext.progress.set(self.progress)


def disconnect_detector(): # pragma: no cover
    blocks = LocalContext.blocks.get(None)
    event_id = LocalContext.event_id.get(None)
    if blocks is not None and event_id is not None:
        for job in blocks._queue.active_jobs:
            for event in job or []:
                if event._id == event_id:
                    return not event.alive
    return False


def setup_middleware(app: FastAPI, *, skip_zerogpu_startup: bool = False):
    mounted = any(middleware.cls is ZeroGPUMiddleware for middleware in app.user_middleware)
    if not mounted:
        app.add_middleware(ZeroGPUMiddleware, skip_zerogpu_startup=skip_zerogpu_startup)


def get_zerogpu_context():
    if zerogpu_mode_enabled() and (request := LocalContext.request.get(None)) is not None:
        scope = cast(ASGIScope | None, request.request.scope if request.request is not None else None)
        return ZeroGPUContext(
            log_emitter=log_emitter,
            worker_contextualizer=WorkerContextualizer,
            disconnect_detector=disconnect_detector,
            server_ports=get_server_ports(scope) if scope is not None else None,
            headers={key.lower(): value for key, value in dict(getattr(request, 'headers', {})).items()},
        )


def patch():
    @wraps(orig_create_app)
    def create_app(*args, **kwargs):
        app = orig_create_app(*args, **kwargs)
        setup_middleware(app, skip_zerogpu_startup=True)
        return app


    @wraps(orig_mount_gradio_app)
    def mount_gradio_app(*args, **kwargs):
        app = orig_mount_gradio_app(*args, **kwargs)
        setup_middleware(app)
        return app


    @wraps(orig_start_server)
    def start_server(*args, **kwargs):
        if zerogpu_mode_enabled():
            zerogpu_startup()
        return orig_start_server(*args, **kwargs)

    App.create_app = create_app
    gr.mount_gradio_app = mount_gradio_app
    routes.mount_gradio_app = mount_gradio_app
    http_server.start_server = start_server
    _patch_queue()
    _patch_exceptions()


def _patch_queue():

    def queue_start(self: Queue):
        orig_queue_start(self)
        create_thread_daemon(start_rpc, self).start()

    def start_rpc(self: Queue):
        self._rpc_queue = SimpleQueue() # pyright: ignore[reportAttributeAccessIssue]
        self._server_pid = os.getpid() # pyright: ignore[reportAttributeAccessIssue]
        while True:
            method_name, args, kwargs = self._rpc_queue.get() # pyright: ignore[reportAttributeAccessIssue]
            method = getattr(self, method_name, None)
            assert callable(method)
            method(*args, **kwargs)

    def rpc_method(method_name: str):
        def method(self: Queue, *args, **kwargs):
            rpc_queue = getattr(self, '_rpc_queue', None)
            server_pid = getattr(self, '_server_pid', None)
            if server_pid != os.getpid() and rpc_queue is not None:
                rpc_queue.put((method_name, args, kwargs))
            else:
                orig_queue_methods[method_name](self, *args, **kwargs)
        return method

    def tracked_iterable__reduce__(self):
        res: tuple = super(TrackedIterable, self).__reduce__() # type: ignore
        cls, base, state, *_ = res
        return cls, base,{**state, **{
            'iterable': None,
            '_tqdm': None,
        }}

    Queue.start = queue_start
    TrackedIterable.__reduce__ = tracked_iterable__reduce__
    for method_name, _method in orig_queue_methods.items():
        setattr(Queue, method_name, rpc_method(method_name))


def _patch_exceptions():
    if ErrorProxy not in ZeroGPUException.__bases__:
        ZeroGPUException.__bases__ += (ErrorProxy,)

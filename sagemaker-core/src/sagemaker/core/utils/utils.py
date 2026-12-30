# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You
# may not use this file except in compliance with the License. A copy of
# the License is located at
#
#     http://aws.amazon.com/apache2.0/
#
# or in the "license" file accompanying this file. This file is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.
"""General-purpose utility helpers for SageMaker core."""

import datetime
import logging
import os
import re
import subprocess
import threading
from collections import OrderedDict

from boto3.session import Session
from botocore.config import Config
from rich import reconfigure
from rich.console import Console
from rich.logging import RichHandler
from rich.style import Style
from rich.theme import Theme
from rich.traceback import install
from typing import Any, Dict, List, Optional, TypeVar, Generic, Type
from sagemaker.core.utils.code_injection.codec import transform
from sagemaker.core.utils.code_injection.constants import Color
from sagemaker.core.utils.user_agent import (
    get_user_agent_extra_suffix,
    register_created_by_user_agent,
)


def add_indent(text, num_spaces=4):
    """Add customizable indent spaces to a given text.

    Parameters:
        text (str): The text to which the indent spaces will be added.
        num_spaces (int): Number of spaces to be added for each level of indentation. Default is 4.

    Returns:
        str: The text with added indent spaces.
    """
    indent = " " * num_spaces
    lines = text.split("\n")
    indented_text = "\n".join(indent + line for line in lines)
    return indented_text.rstrip(" ")


def clean_documentaion(documentation):
    """Clean HTML tags from a documentation string."""
    documentation = re.sub(r"<\/?p>", "", documentation)
    documentation = re.sub(r"<\/?code>", "'", documentation)
    return documentation


def convert_to_snake_case(entity_name):
    """Convert a string to snake_case.

    Args:
        entity_name (str): The string to convert.

    Returns:
        str: The converted string in snake_case.
    """
    snake_case = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", entity_name)
    return re.sub("([a-z0-9])([A-Z])", r"\1_\2", snake_case).lower()


def reformat_file_with_black(filename):
    """Reformat the given file in place using black."""
    try:
        # Run black with specific options using subprocess
        subprocess.run(["black", "-l", "100", filename], check=True)
        print(f"File '{filename}' reformatted successfully.")
    except subprocess.CalledProcessError as e:
        print(f"An error occurred while reformatting '{filename}': {e}")


def remove_html_tags(text):
    """Remove HTML tags from the given text."""
    clean = re.compile("<.*?>")
    return re.sub(clean, "", text)


def escape_special_rst_characters(text):
    # List of special characters that need to be escaped in reStructuredText
    """Escape special reStructuredText characters in the given text."""
    special_characters = ["*", "|"]

    for char in special_characters:
        # Use a regex to find the special character if preceded by a space
        pattern = rf"(?<=\s){re.escape(char)}"
        text = re.sub(pattern, rf"\\{char}", text)

    return text


def get_textual_rich_theme() -> Theme:
    """Get a textual rich theme with customized styling.

    Returns:
        Theme: A textual rich theme
    """
    return Theme(
        {
            "logging.level.info": Style(color=Color.BLUE.value, bold=True),
            "logging.level.debug": Style(color=Color.GREEN.value, bold=True),
            "logging.level.warning": Style(color=Color.YELLOW.value, bold=True),
            "logging.level.error": Style(color=Color.RED.value, bold=True),
            "logging.keyword": Style(color=Color.YELLOW.value, bold=True),
            "repr.attrib_name": Style(color=Color.YELLOW.value, italic=False),
            "repr.attrib_value": Style(color=Color.PURPLE.value, italic=False),
            "repr.bool_true": Style(color=Color.GREEN.value, italic=True),
            "repr.bool_false": Style(color=Color.RED.value, italic=True),
            "repr.call": Style(color=Color.PURPLE.value, bold=True),
            "repr.none": Style(color=Color.PURPLE.value, italic=True),
            "repr.str": Style(color=Color.GREEN.value),
            "repr.path": Style(color=Color.PURPLE.value),
            "repr.filename": Style(color=Color.PURPLE.value),
            "repr.url": Style(color=Color.BLUE.value, underline=True),
            "repr.tag_name": Style(color=Color.PURPLE.value, bold=True),
            "repr.ipv4": Style.null(),
            "repr.ipv6": Style.null(),
            "repr.eui48": Style.null(),
            "repr.eui64": Style.null(),
            "json.bool_true": Style(color=Color.GREEN.value, italic=True),
            "json.bool_false": Style(color=Color.RED.value, italic=True),
            "json.null": Style(color=Color.PURPLE.value, italic=True),
            "json.str": Style(color=Color.GREEN.value),
            "json.key": Style(color=Color.BLUE.value, bold=True),
            "traceback.error": Style(color=Color.BRIGHT_RED.value, italic=True),
            "traceback.border": Style(color=Color.BRIGHT_RED.value),
            "traceback.title": Style(color=Color.BRIGHT_RED.value, bold=True),
        }
    )


RICH_LOGGING_OPT_IN_ENV_VAR = "SAGEMAKER_ENABLE_RICH_LOGGING"

_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})


def is_rich_logging_enabled() -> bool:
    """Whether the user opted in to sagemaker-core's rich console and tracebacks.

    Reconfiguring the global rich console and calling ``rich.traceback.install()``
    override ``sys.excepthook`` and restyle the process-global console, so they are
    opt-in: merely importing the SDK must not change tracebacks or console styling.
    Enable by setting the ``SAGEMAKER_ENABLE_RICH_LOGGING`` environment variable to
    one of ``1``/``true``/``yes``/``on`` (case-insensitive).

    Returns:
        bool: True if rich console/traceback output has been opted into.
    """
    return os.environ.get(RICH_LOGGING_OPT_IN_ENV_VAR, "").strip().lower() in _TRUTHY_ENV_VALUES


textual_rich_console_and_traceback_enabled = False


def enable_textual_rich_console_and_traceback(force: bool = False):
    """Reconfigure the global rich console and install rich error tracebacks.

    This overrides ``sys.excepthook`` (via ``rich.traceback.install``) and restyles
    the process-global rich console. Because those are process-wide side effects, it
    is opt-in and a no-op unless the user opts in via the
    ``SAGEMAKER_ENABLE_RICH_LOGGING`` environment variable
    (see :func:`is_rich_logging_enabled`) or the caller passes ``force=True``. This
    keeps ``import sagemaker`` free of global traceback/console side effects by
    default.

    Args:
        force (bool): Enable regardless of the environment variable, for callers
            that explicitly want rich output. Defaults to False.
    """
    global textual_rich_console_and_traceback_enabled
    if not (force or is_rich_logging_enabled()):
        return
    if not textual_rich_console_and_traceback_enabled:
        theme = get_textual_rich_theme()
        reconfigure(theme=theme)
        console = Console(theme=theme)
        install(console=console)
        textual_rich_console_and_traceback_enabled = True


def get_rich_handler():
    """Return a rich logging handler."""
    handler = RichHandler(markup=True)
    handler.setFormatter(logging.Formatter("%(message)s"))
    return handler


def get_textual_rich_logger(name: str, log_level: str = "INFO") -> logging.Logger:
    """Get a logger, attaching a rich handler only when rich logging is opted in.

    Rich logging (a ``RichHandler`` on the root logger via ``logging.basicConfig``,
    plus the themed console/traceback) is opt-in, so that importing the SDK does not
    reconfigure the root logger or change process-wide log formatting/level. When the
    user has not opted in (see :func:`is_rich_logging_enabled`), this returns the named
    logger without configuring handlers or levels, leaving logging to the application.

    Args:
        name (str): The name of the logger
        log_level (str): The log level to set when rich logging is enabled.
            Accepted values are: "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL".
            Defaults to the value of "INFO".

    Return:
        logging.Logger: The requested logger.
    """
    enable_textual_rich_console_and_traceback()
    if is_rich_logging_enabled():
        handler = get_rich_handler()
        logging.basicConfig(level=getattr(logging, log_level), handlers=[handler])
    return logging.getLogger(name)


logger = get_textual_rich_logger(__name__)

T = TypeVar("T")

SPECIAL_SNAKE_TO_PASCAL_MAPPINGS = {
    "volume_size_in_g_b": "VolumeSizeInGB",
    "volume_size_in_gb": "VolumeSizeInGB",
}


def configure_logging(log_level=None):
    """Configure the logging configuration based on log level.

    Usage:
        Set Environment Variable LOG_LEVEL to DEBUG to see debug logs
        configure_logging()
        configure_logging("DEBUG")

    Args:
        log_level (str): The log level to set.
            Accepted values are: "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL".
            Defaults to the value of the LOG_LEVEL environment variable.
            If argument/environment variable is not set, defaults to "INFO".

    Raises:
        AttributeError: If the log level is invalid.
    """

    if not log_level:
        log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
    _logger = logging.getLogger()
    _logger.setLevel(getattr(logging, log_level))
    # reset any currently associated handlers with log level
    for handler in _logger.handlers:
        _logger.removeHandler(handler)
    rich_handler = get_rich_handler()
    _logger.addHandler(rich_handler)


def is_snake_case(s: str):
    """Return True if the string is snake_case."""
    if not s:
        return False
    if s[0].isupper():
        return False
    if not s.islower() and not s.isalnum():
        return False
    if s.startswith("_") or s.endswith("_"):
        return False
    if "__" in s:
        return False
    return True


def snake_to_pascal(snake_str):
    """Convert a snake_case string to PascalCase.

    Args:
        snake_str (str): The snake_case string to be converted.

    Returns:
        str: The PascalCase string.
    """
    if pascal_str := SPECIAL_SNAKE_TO_PASCAL_MAPPINGS.get(snake_str):
        return pascal_str
    components = snake_str.split("_")
    return "".join(x.title() for x in components[0:])


def pascal_to_snake(pascal_str):
    """Converts a PascalCase string to snake_case.

    Args:
        pascal_str (str): The PascalCase string to be converted.

    Returns:
        str: The converted snake_case string.
    """
    snake_case = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", pascal_str)
    return re.sub("([a-z0-9])([A-Z])", r"\1_\2", snake_case).lower()


def is_not_primitive(obj):
    """Return True if the object is not a primitive value."""
    return not isinstance(obj, (int, float, str, bool, datetime.datetime, bytes))


def is_not_str_dict(obj):
    """Return True if the object is not a string-keyed dict."""
    return not isinstance(obj, dict) or not all(isinstance(k, str) for k in obj.keys())


def is_primitive_list(obj):
    """Return True if all items in the list are primitives."""
    return all(not is_not_primitive(s) for s in obj)


def is_primitive_class(cls):
    """Return True if the class is a primitive type."""
    return cls in (str, int, bool, float, datetime.datetime)


class Unassigned:
    """A custom type used to signify an undefined optional argument."""

    _instance = None

    def __new__(cls):
        """Create and return the singleton instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self):
        """Return clean representation for debugging."""
        return "Unassigned()"

    def __str__(self):
        """Return empty string for clean printing."""
        return ""

    def __iter__(self):
        """Return empty iterator to prevent iteration errors."""
        return iter([])

    def __bool__(self):
        """Return False for truthiness checks."""
        return False


class SingletonMeta(type):
    """Singleton metaclass. Ensures that a single instance of a class using this metaclass is created."""

    _instances = {}

    def __call__(cls, *args, **kwargs):
        """Return an existing instance of the class, or create a new one.

        Overrides the call method so the class behaves as a singleton.
        """
        if cls not in cls._instances:
            instance = super().__call__(*args, **kwargs)
            cls._instances[cls] = instance
        return cls._instances[cls]


class _ClientCacheMeta(type):
    """Metaclass that caches instances per constructor arguments.

    A call with no arguments returns the process-wide default instance, creating it
    from the default credential chain if none exists yet. A call with an explicit
    ``session``, ``region_name`` or ``config`` returns an instance built from exactly
    those arguments, cached so repeated calls with the same objects are cheap. The
    first instance ever created also becomes the default, so code that configures
    ``SageMakerClient(session=...)`` once up front and then relies on bare
    ``SageMakerClient()`` calls keeps working.

    The keyed entries form a small LRU: once ``_MAX_KEYED_ENTRIES`` distinct
    argument sets have been seen, the least recently used one is dropped, so a
    long-lived process that mints a fresh session per unit of work does not retain
    every session and its four boto3 clients forever. The default entry is never
    evicted. Construction is serialized by a lock so concurrent first callers for
    the same key share one instance.

    This replaces a plain singleton, which returned whichever instance was created
    first and silently ignored the session passed on every later call.
    """

    _DEFAULT_KEY = "default"
    _MAX_KEYED_ENTRIES = 32
    _instances: Dict[type, "OrderedDict[Any, Any]"] = {}
    _lock = threading.RLock()

    def __call__(cls, *args, **kwargs):
        """Return a cached instance for these arguments, creating it if needed."""
        key = cls._cache_key(*args, **kwargs)
        with cls._lock:
            cache = cls._instances.setdefault(cls, OrderedDict())
            instance = cache.get(key)
            if instance is not None:
                if key != cls._DEFAULT_KEY:
                    cache.move_to_end(key)
                return instance
            instance = super().__call__(*args, **kwargs)
            cache[key] = instance
            # The first client created in the process becomes the default used by
            # argument-less calls, matching the previous singleton behaviour.
            cache.setdefault(cls._DEFAULT_KEY, instance)
            _ClientCacheMeta._evict(cache, cls._DEFAULT_KEY, cls._MAX_KEYED_ENTRIES)
            return instance

    @staticmethod
    def _evict(cache, default_key, max_keyed_entries):
        """Drop least recently used keyed entries beyond the cap; keep the default."""
        keyed = [k for k in cache if k != default_key]
        for key in keyed[: max(0, len(keyed) - max_keyed_entries)]:
            del cache[key]


class SageMakerClient(metaclass=_ClientCacheMeta):
    """Cached factory for SageMaker boto3 clients.

    Clients are cached per (session, region_name, config, endpoint_url). Passing an
    explicit boto3 ``session`` always yields clients signed with that session's
    credentials, even if a client for a different session was created earlier in the
    process. Calling ``SageMakerClient()`` with no arguments returns the process default.
    """

    @classmethod
    def _cache_key(
        cls,
        session: Session = None,
        region_name: str = None,
        config: Config = None,
        endpoint_url: str = None,
    ):
        """Build the cache key for a constructor call.

        Sessions and configs are keyed by identity: two distinct boto3 sessions must
        never share a client even if they look alike, because credentials live on the
        session object. The cached instance keeps references to both, so the ids
        cannot be recycled while the entry is alive.
        """
        if session is None and region_name is None and config is None and endpoint_url is None:
            return cls._DEFAULT_KEY
        return (
            id(session) if session is not None else None,
            region_name,
            id(config) if config is not None else None,
            endpoint_url,
        )

    @classmethod
    def reset(cls):
        """Drop every cached instance, including the default."""
        with _ClientCacheMeta._lock:
            _ClientCacheMeta._instances.pop(cls, None)

    def __init__(
        self,
        session: Session = None,
        region_name: str = None,
        config: Config = None,
        endpoint_url: str = None,
    ):
        """Initialize the SageMakerClient with a boto3 session, region, and service name.

        Creates a boto3 client using the provided session, region, and service.
        ``endpoint_url``, when set, applies to the ``sagemaker`` client only; the
        runtime, feature store and metrics clients keep their default endpoints.
        """
        if session is None:
            logger.debug("No boto3 session provided. Creating a new session.")
            session = Session(region_name=region_name)

        if region_name is None:
            logger.debug("No region provided. Using the session's region.")
            region_name = session.region_name

        if config is None:
            if _retries_configured_outside_code(session):
                # An explicit Config outranks env vars and the shared config file,
                # so only supply the SDK's retry default when the user set neither.
                logger.debug("No config provided. Using retry settings from env/config.")
                config = Config()
            else:
                logger.debug("No config provided. Using default config.")
                config = Config(retries={"max_attempts": 10, "mode": "standard"})

        # Keep the caller's config object alive: the cache key uses its identity.
        self._base_config = config
        user_agent_extra = get_user_agent_extra_suffix()
        if config.user_agent_extra:
            user_agent_extra = f"{config.user_agent_extra} {user_agent_extra}"
        self.config = config.merge(Config(user_agent_extra=user_agent_extra))
        self.session = session
        self.region_name = region_name

        self.endpoint_url = endpoint_url

        sagemaker_kwargs = {"endpoint_url": endpoint_url} if endpoint_url else {}
        self.sagemaker_client = register_created_by_user_agent(
            session.client(
                "sagemaker", region_name=region_name, config=self.config, **sagemaker_kwargs
            )
        )
        self.sagemaker_runtime_client = register_created_by_user_agent(
            session.client("sagemaker-runtime", region_name=region_name, config=self.config)
        )
        self.sagemaker_featurestore_runtime_client = register_created_by_user_agent(
            session.client(
                "sagemaker-featurestore-runtime", region_name=region_name, config=self.config
            )
        )
        self.sagemaker_metrics_client = register_created_by_user_agent(
            session.client("sagemaker-metrics", region_name=region_name, config=self.config)
        )
        self._other_clients: Dict[str, Any] = {}
        self._other_clients_lock = threading.Lock()

    def get_client(self, service_name: str) -> Any:
        """Get the client of corresponding service

        Args:
            service_name (str): the service name

        Returns:
            Any: the client of that service
        """
        service_name = service_name.replace("-", "_")
        return getattr(self, service_name + "_client")

    def get_other_client(self, service_name: str) -> Any:
        """A client of another AWS service on this session, region, and config, built once.

        The SageMaker family is built in ``__init__``. Any other service (``cloudwatch``,
        ``logs``, ...) is built on the first call and kept on this cached instance, so a
        caller in a loop pays the client construction once per (session, region, config).
        """
        with self._other_clients_lock:
            client = self._other_clients.get(service_name)
            if client is None:
                client = register_created_by_user_agent(
                    self.session.client(
                        service_name, region_name=self.region_name, config=self.config
                    )
                )
                self._other_clients[service_name] = client
            return client


_RETRY_ENV_VARS = ("AWS_RETRY_MODE", "AWS_MAX_ATTEMPTS")
_RETRY_CONFIG_KEYS = ("retry_mode", "max_attempts")


def _retries_configured_outside_code(session: Session) -> bool:
    """Return True if the user set retry behaviour via env vars or the shared config file.

    These are the two sources botocore consults for retries when no explicit
    ``Config(retries=...)`` is passed; a synthesized one would silently override them.
    """
    if any(os.environ.get(name) for name in _RETRY_ENV_VARS):
        return True
    try:
        scoped = session._session.get_scoped_config()
    except Exception:  # pylint: disable=broad-except
        # e.g. ProfileNotFound; botocore will surface that on first call anyway.
        return False
    if not isinstance(scoped, dict):
        return False
    return any(key in scoped for key in _RETRY_CONFIG_KEYS)


class ResourceIterator(Generic[T]):
    """ResourceIterator class to iterate over a list of resources."""

    def __init__(
        self,
        client: SageMakerClient,
        summaries_key: str,
        summary_name: str,
        resource_cls: Type[T],
        list_method: str,
        list_method_kwargs: dict = {},
        custom_key_mapping: dict = None,
        session=None,
        region: Optional[str] = None,
        extra_init_data: dict = None,
    ):
        """Initialize a ResourceIterator object

        Args:
            client (SageMakerClient): The sagemaker client object used to make list method calls.
            summaries_key (str): The summaries key string used to access the list of summaries in the response.
            summary_name (str): The summary name used to transform list response data.
            resource_cls (Type[T]): The resource class to be instantiated for each resource object.
            list_method (str): The list method string used to make list calls to the client.
            list_method_kwargs (dict, optional): The kwargs used to make list method calls. Defaults to {}.
            custom_key_mapping (dict, optional): The custom key mapping used to map keys from
                summary object to those expected from resource object during initialization.
                Defaults to None.
            session (boto3.session.Session, optional): The session the list call was made with.
                Each returned resource is bound to it, so its refresh and other object methods
                use the same account. Defaults to None (the process default client).
            region (str, optional): The region the list call was made in. Defaults to None.
            extra_init_data (dict, optional): Attributes set on every resource in addition to
                the summary, for a list argument the summary does not echo back (for example
                the ``hub_name`` a ``ListHubContents`` call was made with). Defaults to None.
        """
        self.summaries_key = summaries_key
        self.summary_name = summary_name
        self.client = client
        self.list_method = list_method
        self.list_method_kwargs = list_method_kwargs
        self.custom_key_mapping = custom_key_mapping
        self.session = session
        self.region = region
        self.extra_init_data = extra_init_data or {}

        self.resource_cls = resource_cls
        self.index = 0
        self.summary_list = []
        self.next_token = None

    def __iter__(self):
        """Return the iterator object."""
        return self

    def __next__(self) -> T:

        # If there are summaries in the summary_list, return the next summary
        """Return the next item from the iterator."""
        if len(self.summary_list) > 0 and self.index < len(self.summary_list):
            # Get the next summary from the resource summary_list
            summary = self.summary_list[self.index]
            self.index += 1

            # Initialize the resource object
            if is_primitive_class(self.resource_cls):
                # If the resource class is a primitive class, there will be only one element in the summary
                resource_object = list(summary.values())[0]
            else:
                # Transform the resource summary into format to initialize object
                init_data = transform(summary, self.summary_name)

                if self.custom_key_mapping:
                    init_data = {self.custom_key_mapping.get(k, k): v for k, v in init_data.items()}

                # Filter out the fields that are not in the resource class
                fields = self.resource_cls.__annotations__
                init_data = {k: v for k, v in init_data.items() if k in fields}
                for key, value in self.extra_init_data.items():
                    init_data.setdefault(key, value)

                resource_object = self.resource_cls(**init_data)

                # Bind the resource to the session/region it was listed with
                if hasattr(resource_object, "_set_client_context"):
                    resource_object._set_client_context(  # pylint: disable=protected-access
                        session=self.session, region=self.region
                    )

            # If the resource object has refresh method, refresh and return it
            if hasattr(resource_object, "refresh"):
                resource_object.refresh()
            return resource_object

        # If index reached the end of summary_list, and there is no next token, raise StopIteration
        elif (
            len(self.summary_list) > 0
            and self.index >= len(self.summary_list)
            and (not self.next_token)
        ):
            raise StopIteration

        # Otherwise, get the next page of summaries by calling the list method with the next token if available
        else:
            while True:
                previous_token = self.next_token
                if self.next_token:
                    response = getattr(self.client, self.list_method)(
                        NextToken=self.next_token, **self.list_method_kwargs
                    )
                else:
                    response = getattr(self.client, self.list_method)(**self.list_method_kwargs)

                self.summary_list = response.get(self.summaries_key, [])
                self.next_token = response.get("NextToken", None)
                self.index = 0

                if len(self.summary_list) > 0:
                    return self.__next__()

                # A page can be empty and still carry a NextToken (the service
                # filters results after paginating), so an empty page only ends
                # the iteration when there is no further page. A NextToken that
                # comes back unchanged would page forever, so it also ends the
                # iteration (the same consecutive-repeat check botocore paginators do).
                if not self.next_token or self.next_token == previous_token:
                    raise StopIteration


def serialize(value: Any) -> Any:
    """Serialize an object recursively by converting all objects to JSON-serializable types

    Args:
       value (Any): The object to be serialized

    Returns:
        Any: The serialized object
    """
    from sagemaker.core.helper.pipeline_variable import PipelineVariable

    if value is None or isinstance(value, type(Unassigned())):
        return None
    elif isinstance(value, PipelineVariable):
        # Return PipelineVariables as-is (Join, ExecutionVariables, etc.)
        return value
    elif isinstance(value, Dict):
        # if the value is a dict, use _serialize_dict() to serialize it recursively
        return _serialize_dict(value)
    elif isinstance(value, List):
        # if the value is a dict, use _serialize_list() to serialize it recursively
        return _serialize_list(value)
    elif is_not_primitive(value):
        # if the value is a dict, use _serialize_shape() to serialize it recursively
        return _serialize_shape(value)
    else:
        return value


def _serialize_dict(value: Dict) -> dict:
    """Serialize all values in a dict recursively

    Args:
       value (dict): The dict to be serialized

    Returns:
        dict: The serialized dict
    """
    serialized_dict = {}
    # Drop only Unassigned/None; preserve valid falsy values like False, 0, "".
    for k, v in value.items():
        serialize_result = serialize(v)
        if serialize_result is not None:
            serialized_dict[k] = serialize_result
    return serialized_dict


def _serialize_list(value: List) -> list:
    """Serialize all objects in a list

    Args:
       value (list): The dict to be serialized

    Returns:
        list: The serialized list
    """
    serialized_list = []
    # Drop only Unassigned/None; preserve valid falsy values like False, 0, "".
    for v in value:
        serialize_result = serialize(v)
        if serialize_result is not None:
            serialized_list.append(serialize_result)
    return serialized_list


# Members the service requires even when they are False or 0. Other falsy values are not sent.
_MEMBERS_SENT_WHEN_FALSY = {
    "TracingConfig": frozenset({"enable_tracing", "initial_sampling_percentage"}),
    # A MinInstanceCount of 0 lets an inference-component endpoint scale to zero instances.
    "ProductionVariantManagedInstanceScaling": frozenset({"min_instance_count"}),
}


def _serialize_shape(value: Any) -> dict:
    """Serialize a shape object defined in resource.py or shape.py to a dict

    Args:
       value (Any): The shape to be serialized

    Returns:
        dict: The dict of serialized shape
    """
    serialized_dict = {}
    sent_when_falsy = set()
    for cls in type(value).__mro__:
        sent_when_falsy |= _MEMBERS_SENT_WHEN_FALSY.get(cls.__name__, frozenset())
    for k, v in vars(value).items():
        serialize_result = serialize(v)
        if serialize_result or (k in sent_when_falsy and serialize_result is not None):
            key = snake_to_pascal(k) if is_snake_case(k) else k
            serialized_dict.update({key[0].upper() + key[1:]: serialize_result})
    return serialized_dict

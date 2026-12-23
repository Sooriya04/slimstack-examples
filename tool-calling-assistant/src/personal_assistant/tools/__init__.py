"""Tool collections for the SlimStack personal assistant."""

from personal_assistant.tools.calculator_tools import CALCULATOR_TOOLS, calculate
from personal_assistant.tools.file_tools import (
    FILE_TOOLS,
    append_to_file,
    create_file,
    delete_file,
    edit_file,
    read_file,
    search_in_file,
)
from personal_assistant.tools.fs_tools import (
    FS_TOOLS,
    copy_file,
    create_dir,
    file_info,
    find_files,
    list_dir,
    move_file,
)
from personal_assistant.tools.random_tools import (
    RANDOM_TOOLS,
    generate_password,
    generate_random_number,
)
from personal_assistant.tools.text_tools import (
    TEXT_TOOLS,
    count_characters,
    count_words,
    get_text_stats,
)
from personal_assistant.tools.time_tools import (
    TIME_TOOLS,
    get_current_date,
    get_current_datetime,
    get_current_day,
    get_current_time,
    get_timezone_info,
)
from personal_assistant.tools.unit_tools import (
    UNIT_TOOLS,
    convert_unit,
    list_supported_units,
)

ALL_TOOLS = [
    *TIME_TOOLS,
    *UNIT_TOOLS,
    *TEXT_TOOLS,
    *CALCULATOR_TOOLS,
    *RANDOM_TOOLS,
    *FILE_TOOLS,
    *FS_TOOLS,
]

__all__ = [
    "ALL_TOOLS",
    "CALCULATOR_TOOLS",
    "FILE_TOOLS",
    "FS_TOOLS",
    "RANDOM_TOOLS",
    "TEXT_TOOLS",
    "TIME_TOOLS",
    "UNIT_TOOLS",
    "append_to_file",
    "calculate",
    "convert_unit",
    "copy_file",
    "count_characters",
    "count_words",
    "create_dir",
    "create_file",
    "delete_file",
    "edit_file",
    "file_info",
    "find_files",
    "generate_password",
    "generate_random_number",
    "get_current_date",
    "get_current_datetime",
    "get_current_day",
    "get_current_time",
    "get_text_stats",
    "get_timezone_info",
    "list_dir",
    "list_supported_units",
    "move_file",
    "read_file",
    "search_in_file",
]

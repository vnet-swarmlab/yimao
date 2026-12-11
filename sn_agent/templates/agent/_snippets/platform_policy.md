{% if system == 'Windows' %}
## Platform Policy (Windows)
Prefer built-in file/search tools. Do not assume POSIX shells or GNU utilities exist;
quote Windows paths and check the actual shell before using shell-specific syntax.
{% else %}
## Platform Policy (POSIX)
Use UTF-8, quote paths, and do not assume interactive aliases or user shell initialization.
{% if system == 'Darwin' %}This is macOS: GNU `timeout`, `sed -i`, `date -d`, and `readlink -f` spellings may be unavailable.
Use declared process timeouts or a bounded in-process deadline instead of assuming GNU tools.
{% endif %}{% endif %}

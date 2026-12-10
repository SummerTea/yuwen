/* Minimal portable non-JIT 8-bit PCRE2 10.47 configuration for yuwen cgo build. */
#ifndef PCRE2_YUWEN_CONFIG_H
#define PCRE2_YUWEN_CONFIG_H

#define HAVE_ASSERT_H 1
#define HAVE_INTTYPES_H 1
#define HAVE_LIMITS_H 1
#define HAVE_MEMMOVE 1
#define HAVE_STDINT_H 1
#define HAVE_STDIO_H 1
#define HAVE_STDLIB_H 1
#define HAVE_STRERROR 1
#define HAVE_STRING_H 1
#define STDC_HEADERS 1

#ifndef _WIN32
#define HAVE_UNISTD_H 1
#endif

#define SUPPORT_PCRE2_8 1
#define SUPPORT_UNICODE 1

#ifndef PCRE2_CODE_UNIT_WIDTH
#define PCRE2_CODE_UNIT_WIDTH 8
#endif
#ifndef PCRE2_STATIC
#define PCRE2_STATIC 1
#endif
#ifndef PCRE2_EXPORT
#define PCRE2_EXPORT
#endif

#ifndef LINK_SIZE
#define LINK_SIZE 2
#endif
#ifndef HEAP_LIMIT
#define HEAP_LIMIT 20000000
#endif
#ifndef MATCH_LIMIT
#define MATCH_LIMIT 10000000
#endif
#ifndef MATCH_LIMIT_DEPTH
#define MATCH_LIMIT_DEPTH 10000000
#endif
#ifndef MAX_VARLOOKBEHIND
#define MAX_VARLOOKBEHIND 255
#endif
#ifndef NEWLINE_DEFAULT
#define NEWLINE_DEFAULT 2
#endif
#ifndef PARENS_NEST_LIMIT
#define PARENS_NEST_LIMIT 250
#endif
#ifndef MAX_NAME_COUNT
#define MAX_NAME_COUNT 10000
#endif
#ifndef MAX_NAME_SIZE
#define MAX_NAME_SIZE 128
#endif
#ifndef PCRE2GREP_BUFSIZE
#define PCRE2GREP_BUFSIZE 20480
#endif
#ifndef PCRE2GREP_MAX_BUFSIZE
#define PCRE2GREP_MAX_BUFSIZE 1048576
#endif

#ifndef _ALL_SOURCE
#define _ALL_SOURCE 1
#endif
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif

#define VERSION "10.47"

#endif /* PCRE2_YUWEN_CONFIG_H */

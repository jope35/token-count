_DIGITS = "0123456789"
_HEX_DIGITS = "0123456789abcdefABCDEF"


class _IncompleteJSON(Exception):
    pass


class _InvalidJSON(Exception):
    pass


class _Parser:
    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    def peek(self) -> str:
        if self.pos >= len(self.text):
            raise _IncompleteJSON
        return self.text[self.pos]

    def take(self) -> str:
        char = self.peek()
        self.pos += 1
        return char

    def skip_whitespace(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos] in " \t\r\n":
            self.pos += 1

    def expect(self, expected: str) -> None:
        if self.take() != expected:
            raise _InvalidJSON

    def parse_object(self) -> None:
        self.expect("{")
        self.skip_whitespace()
        if self.pos < len(self.text) and self.text[self.pos] == "}":
            self.pos += 1
            return
        while True:
            self.parse_string()
            self.skip_whitespace()
            self.expect(":")
            self.skip_whitespace()
            self.parse_value()
            self.skip_whitespace()
            delimiter = self.take()
            if delimiter == "}":
                return
            if delimiter != ",":
                raise _InvalidJSON
            self.skip_whitespace()

    def parse_array(self) -> None:
        self.expect("[")
        self.skip_whitespace()
        if self.pos < len(self.text) and self.text[self.pos] == "]":
            self.pos += 1
            return
        while True:
            self.parse_value()
            self.skip_whitespace()
            delimiter = self.take()
            if delimiter == "]":
                return
            if delimiter != ",":
                raise _InvalidJSON
            self.skip_whitespace()

    def parse_value(self) -> None:
        char = self.peek()
        if char == "{":
            self.parse_object()
        elif char == "[":
            self.parse_array()
        elif char == '"':
            self.parse_string()
        elif char == "t":
            self.parse_literal("true")
        elif char == "f":
            self.parse_literal("false")
        elif char == "n":
            self.parse_literal("null")
        elif char == "-" or char in _DIGITS:
            self.parse_number()
        else:
            raise _InvalidJSON

    def parse_literal(self, literal: str) -> None:
        for expected in literal:
            if self.take() != expected:
                raise _InvalidJSON

    def parse_string(self) -> None:
        self.expect('"')
        while True:
            char = self.take()
            if char == '"':
                return
            if char == "\\":
                self.parse_escape()
            elif ord(char) < 0x20:
                raise _InvalidJSON

    def parse_escape(self) -> None:
        char = self.take()
        if char in '"\\/bfnrt':
            return
        if char != "u":
            raise _InvalidJSON
        for _ in range(4):
            if self.take() not in _HEX_DIGITS:
                raise _InvalidJSON

    def parse_number(self) -> None:
        if self.peek() == "-":
            self.pos += 1
            if self.pos >= len(self.text):
                raise _IncompleteJSON
        if self.peek() == "0":
            self.pos += 1
            if self.pos < len(self.text) and self.text[self.pos] in _DIGITS:
                raise _InvalidJSON
        elif self.peek() in "123456789":
            self.pos += 1
            while self.pos < len(self.text) and self.text[self.pos] in _DIGITS:
                self.pos += 1
        else:
            raise _InvalidJSON
        if self.pos < len(self.text) and self.text[self.pos] == ".":
            self.pos += 1
            if self.pos >= len(self.text):
                raise _IncompleteJSON
            if self.text[self.pos] not in _DIGITS:
                raise _InvalidJSON
            while self.pos < len(self.text) and self.text[self.pos] in _DIGITS:
                self.pos += 1
        if self.pos < len(self.text) and self.text[self.pos] in "eE":
            self.pos += 1
            if self.pos >= len(self.text):
                raise _IncompleteJSON
            if self.text[self.pos] in "+-":
                self.pos += 1
                if self.pos >= len(self.text):
                    raise _IncompleteJSON
            if self.text[self.pos] not in _DIGITS:
                raise _InvalidJSON
            while self.pos < len(self.text) and self.text[self.pos] in _DIGITS:
                self.pos += 1


def is_json_record_prefix(text: str) -> bool:
    if not text.startswith("{"):
        return False
    parser = _Parser(text)
    try:
        parser.parse_object()
    except _IncompleteJSON:
        return True
    except _InvalidJSON:
        return False
    return False

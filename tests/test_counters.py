import json
import os
import unittest

import httpx

from tokencount import counters

try:
    from tokenizers import Tokenizer

    HAS_TOKENIZERS = True
except ImportError:
    HAS_TOKENIZERS = False

try:
    import tiktoken

    from tokencount import kimi

    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False

KNOWN_STRING = "The quick brown fox jumps over the lazy dog. 0123456789"
EXPECTED_HF_LOCAL = {
    "tokenizers/deepseek-flash.json": 15,
    "tokenizers/deepseek-v4-pro.json": 15,
    "tokenizers/mistral-large-4.json": 15,
    "tokenizers/mistral-small-2603.json": 21,
    "tokenizers/mistral-medium-3-5.json": 21,
}
# keyed by tokenizer_file dir; verified against tiktoken 0.14.0 on the
# vendored files: the same 15 ids on all four (plain-text ids are identical)
EXPECTED_KIMI_LOCAL = {
    "tokenizers/kimi-k3.1-pro": 15,
    "tokenizers/kimi-k3": 15,
    "tokenizers/kimi-k2.7-code": 15,
    "tokenizers/kimi-k2.6": 15,
}
KIMI_LOCAL_MISSING = not all(os.path.isdir(d) for d in EXPECTED_KIMI_LOCAL)


def use_mock(handler):
    counters.TRANSPORT = httpx.MockTransport(handler)


class CounterTestCase(unittest.TestCase):
    def setUp(self):
        counters.TRANSPORT = None
        counters._BASELINE_CACHE.clear()
        counters._TOKENIZER_CACHE.clear()
        counters.RETRY_WAIT_SECONDS = 0
        counters.CALL_DELAY_SECONDS = 0

    def tearDown(self):
        counters.TRANSPORT = None
        counters._BASELINE_CACHE.clear()
        counters._TOKENIZER_CACHE.clear()


class TestApiStrategies(CounterTestCase):
    def test_openai_parses_input_tokens(self):
        def handler(request):
            assert request.url.path == "/v1/responses/input_tokens"
            assert request.headers["authorization"] == "Bearer k"
            assert json.loads(request.content) == {
                "model": "gpt-6.2-astra",
                "input": "hello",
            }
            return httpx.Response(200, json={"input_tokens": 42})

        use_mock(handler)
        self.assertEqual(
            counters.count_tokens("openai_api", "gpt-6.2-astra", "hello", key="k"), 42
        )

    def test_anthropic_version_header_and_baseline_subtraction(self):
        seen = []

        def handler(request):
            assert request.url.path == "/v1/messages/count_tokens"
            assert request.headers["anthropic-version"] == "2026-10-21"
            assert request.headers["x-api-key"] == "k"
            text = json.loads(request.content)["messages"][0]["content"]
            seen.append(text)
            return httpx.Response(200, json={"input_tokens": 10 + len(text)})

        use_mock(handler)
        self.assertEqual(
            counters.count_tokens("anthropic_api", "claude-sonnet-5-5", "abc", key="k"),
            3,
        )
        self.assertEqual(seen[0], "x")

    def test_anthropic_baseline_cached_per_model(self):
        seen = []

        def handler(request):
            text = json.loads(request.content)["messages"][0]["content"]
            seen.append(text)
            return httpx.Response(200, json={"input_tokens": 10 + len(text)})

        use_mock(handler)
        counters.count_tokens("anthropic_api", "claude-sonnet-5-5", "ab", key="k")
        counters.count_tokens("anthropic_api", "claude-sonnet-5-5", "abcd", key="k")
        self.assertEqual(seen, ["x", "ab", "abcd"])

    def test_google_route_query_key_and_zero_baseline(self):
        calls = []

        def handler(request):
            calls.append(request)
            assert request.url.host == "generativelanguage.googleapis.com"
            assert request.url.path.endswith(":countTokens")
            assert request.url.params["key"] == "k"
            body = json.loads(request.content)
            assert body == {
                "contents": [{"role": "user", "parts": [{"text": "abc"}]}]
            }
            return httpx.Response(200, json={"totalTokens": 9})

        use_mock(handler)
        self.assertEqual(
            counters.count_tokens("google_api", "gemini-4-neon", "abc", key="k"), 9
        )
        self.assertEqual(len(calls), 1)

    def test_zai_usage_prompt_tokens(self):
        def handler(request):
            assert str(request.url) == "https://api.z.ai/api/paas/v4/tokenizer"
            assert request.headers["authorization"] == "Bearer k"
            body = json.loads(request.content)
            assert body["model"] == "glm-5.3"
            assert body["messages"][0]["role"] == "user"
            return httpx.Response(
                200,
                json={
                    "usage": {"prompt_tokens": 5 + len(body["messages"][0]["content"])}
                },
            )

        use_mock(handler)
        self.assertEqual(
            counters.count_tokens("zai_api", "glm-5.3", "abcd", key="k"), 4
        )

    def test_kimi_route(self):
        def handler(request):
            assert (
                str(request.url)
                == "https://api.moonshot.ai/v1/tokenizers/estimate-token-count"
            )
            body = json.loads(request.content)
            assert body["model"] == "kimi-k3"
            return httpx.Response(
                200,
                json={
                    "data": {"total_tokens": 7 + len(body["messages"][0]["content"])}
                },
            )

        use_mock(handler)
        self.assertEqual(counters.count_tokens("kimi_api", "kimi-k3", "ab", key="k"), 2)

    def test_missing_key_raises_missing_key_error(self):
        with self.assertRaises(counters.MissingKeyError) as cm:
            counters.count_tokens("openai_api", "gpt-6.2-astra", "x", key=None)
        self.assertEqual(cm.exception.env, "OPENAI_API_KEY")

    def test_429_retried_then_succeeds(self):
        state = {"n": 0}

        def handler(request):
            state["n"] += 1
            if state["n"] < 3:
                return httpx.Response(429, json={"error": "rate limited"})
            return httpx.Response(200, json={"input_tokens": 5})

        use_mock(handler)
        self.assertEqual(counters.count_tokens("openai_api", "m", "x", key="k"), 5)
        self.assertEqual(state["n"], 3)

    def test_429_succeeds_on_fifth_attempt(self):
        self.assertEqual(counters.RETRY_ATTEMPTS, 5)
        state = {"n": 0}

        def handler(request):
            state["n"] += 1
            if state["n"] < 5:
                return httpx.Response(429, json={"error": "rate limited"})
            return httpx.Response(200, json={"input_tokens": 5})

        use_mock(handler)
        self.assertEqual(counters.count_tokens("openai_api", "m", "x", key="k"), 5)
        self.assertEqual(state["n"], 5)

    def test_429_gives_up_after_retry_attempts(self):
        state = {"n": 0}

        def handler(request):
            state["n"] += 1
            return httpx.Response(429, json={"error": "rate limited"})

        use_mock(handler)
        with self.assertRaises(httpx.HTTPStatusError):
            counters.count_tokens("openai_api", "m", "x", key="k")
        self.assertEqual(state["n"], counters.RETRY_ATTEMPTS)

    def test_400_maps_to_unsupported_model(self):
        def handler(request):
            return httpx.Response(400, json={"error": {"message": "unknown model"}})

        use_mock(handler)
        with self.assertRaises(counters.UnsupportedModelError):
            counters.count_tokens("zai_api", "glm-5.4", "x", key="k")

    def test_baseline_zero_for_openai_and_google_without_http(self):
        def handler(request):
            raise AssertionError("no HTTP call expected")

        use_mock(handler)
        self.assertEqual(counters.baseline_tokens("openai_api", "m", "k"), 0)
        self.assertEqual(counters.baseline_tokens("google_api", "m", "k"), 0)

    def test_hf_local_requires_tokenizer_file(self):
        with self.assertRaises(ValueError):
            counters.count_tokens("hf_local", "m", "x")

    def test_kimi_local_requires_tokenizer_file(self):
        with self.assertRaises(ValueError):
            counters.count_tokens("kimi_local", "m", "x")


@unittest.skipUnless(HAS_TOKENIZERS, "needs tokenizers")
class TestHfLocal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for path in EXPECTED_HF_LOCAL:
            if path not in counters._TOKENIZER_CACHE:
                counters._TOKENIZER_CACHE[path] = Tokenizer.from_file(path)

    def test_hf_local_known_vectors(self):
        for path, expected in EXPECTED_HF_LOCAL.items():
            with self.subTest(path=path):
                self.assertEqual(
                    counters.count_tokens(
                        "hf_local", "x", KNOWN_STRING, tokenizer_file=path
                    ),
                    expected,
                )

    def test_hf_local_no_baseline(self):
        for path in EXPECTED_HF_LOCAL:
            with self.subTest(path=path):
                direct = len(
                    counters._TOKENIZER_CACHE[path].encode(
                        KNOWN_STRING, add_special_tokens=False
                    ).ids
                )
                self.assertEqual(
                    counters.count_tokens(
                        "hf_local", "x", KNOWN_STRING, tokenizer_file=path
                    ),
                    direct,
                )

    def test_hf_local_no_special_tokens(self):
        for path in EXPECTED_HF_LOCAL:
            with self.subTest(path=path):
                tok = counters._TOKENIZER_CACHE[path]
                raw = len(tok.encode(KNOWN_STRING, add_special_tokens=False).ids)
                wrapped = len(tok.encode(KNOWN_STRING).ids)
                self.assertLessEqual(raw, wrapped)
                # current files use a ByteLevel post-processor that adds no
                # specials; a future TemplateProcessing file must fail visibly
                self.assertEqual(raw, wrapped)


@unittest.skipUnless(
    HAS_TIKTOKEN and not KIMI_LOCAL_MISSING, "needs tiktoken and vendored kimi dirs"
)
class TestKimiLocal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for path in EXPECTED_KIMI_LOCAL:
            kimi.load_encoding(path)

    def test_kimi_local_known_vectors(self):
        for path, expected in EXPECTED_KIMI_LOCAL.items():
            with self.subTest(path=path):
                self.assertEqual(
                    counters.count_tokens(
                        "kimi_local", "x", KNOWN_STRING, tokenizer_file=path
                    ),
                    expected,
                )

    def test_kimi_local_end_of_msg_on_k3_line(self):
        # K3/K3.1-Pro config has <|end_of_msg|> at id 163586; it must encode
        # as exactly that one special id
        for path in ("tokenizers/kimi-k3", "tokenizers/kimi-k3.1-pro"):
            with self.subTest(path=path):
                enc = kimi._ENCODING_CACHE[path]
                self.assertEqual(
                    enc.encode("<|end_of_msg|>", allowed_special="all"), [163586]
                )

    def test_kimi_local_im_end_on_k2_line(self):
        # K2.6/K2.7-Code config has <|im_end|> at id 163586 and no
        # <|end_of_msg|>, which must fall back to multiple plain ids
        for path in ("tokenizers/kimi-k2.6", "tokenizers/kimi-k2.7-code"):
            with self.subTest(path=path):
                enc = kimi._ENCODING_CACHE[path]
                self.assertEqual(
                    enc.encode("<|im_end|>", allowed_special="all"), [163586]
                )
                self.assertGreater(
                    len(enc.encode("<|end_of_msg|>", allowed_special="all")), 1
                )


@unittest.skipUnless(HAS_TIKTOKEN, "needs tiktoken")
class TestTiktokenCrossCheck(unittest.TestCase):
    _encoding = None

    @classmethod
    def setUpClass(cls):
        cls._encoding = tiktoken.get_encoding("o200k_base")

    def test_openai_encoding_vector(self):
        # same encoding name as the openai_api counter's live test
        expected = len(self._encoding.encode(KNOWN_STRING))
        self.assertEqual(expected, 15)


class LiveTestCase(unittest.TestCase):
    def setUp(self):
        counters.TRANSPORT = None
        counters._BASELINE_CACHE.clear()
        counters._TOKENIZER_CACHE.clear()


def live_key(strategy):
    # process env only: a local .env must not turn every test run into live API calls
    return os.environ.get(counters.STRATEGY_KEY_ENV[strategy])


@unittest.skipUnless(live_key("openai_api"), "needs OPENAI_API_KEY")
class TestLiveOpenAI(LiveTestCase):
    def test_input_tokens_matches_tiktoken_vector(self):
        import tiktoken

        text = "The quick brown fox jumps over the lazy dog"
        expected = len(tiktoken.get_encoding("o200k_base").encode(text))
        got = counters.count_tokens(
            "openai_api", "gpt-6.2-astra", text, key=live_key("openai_api")
        )
        self.assertEqual(got, expected)

    def test_single_char_counts_as_one_token(self):
        # A string input is a user-role message, so this also pins that the
        # input_tokens wrapper for openai_api is zero (baseline 0). If this
        # fails by a constant, switch openai_api to a probed baseline.
        got = counters.count_tokens(
            "openai_api", "gpt-6.2-astra", "x", key=live_key("openai_api")
        )
        self.assertEqual(got, 1)


@unittest.skipUnless(live_key("anthropic_api"), "needs ANTHROPIC_API_KEY")
class TestLiveAnthropic(LiveTestCase):
    def test_anthropic_version_2026_10_21_accepted(self):
        n = counters.count_tokens(
            "anthropic_api",
            "claude-sonnet-5-5",
            "hello world",
            key=live_key("anthropic_api"),
        )
        self.assertGreater(n, 0)


@unittest.skipUnless(live_key("google_api"), "needs GOOGLE_API_KEY")
class TestLiveGoogle(LiveTestCase):
    def test_count_tokens_query_key_works_and_wrapper_is_zero(self):
        key = live_key("google_api")
        self.assertGreater(
            counters.count_tokens(
                "google_api", "gemini-4-neon", "hello world", key=key
            ),
            0,
        )
        self.assertLessEqual(
            counters.count_tokens("google_api", "gemini-4-neon", "a", key=key), 2
        )


@unittest.skipUnless(live_key("zai_api"), "needs Z_AI_API_KEY")
class TestLiveZai(LiveTestCase):
    def test_tokenizer_endpoint_counts(self):
        n = counters.count_tokens(
            "zai_api", "glm-5.3", "hello world", key=live_key("zai_api")
        )
        self.assertGreater(n, 0)


@unittest.skipUnless(live_key("kimi_api"), "needs MOONSHOT_API_KEY")
class TestLiveKimi(LiveTestCase):
    def test_moonshot_route_counts(self):
        n = counters.count_tokens(
            "kimi_api", "kimi-k3", "hello world", key=live_key("kimi_api")
        )
        self.assertGreater(n, 0)


class TestLiveWrapperConstancy(LiveTestCase):
    def test_message_based_wrapper_constant_across_sizes(self):
        for strategy, model in [
            ("anthropic_api", "claude-sonnet-5-5"),
            ("zai_api", "glm-5.3"),
            ("kimi_api", "kimi-k3"),
        ]:
            key = live_key(strategy)
            if not key:
                continue
            with self.subTest(strategy=strategy):
                c1 = counters.count_tokens(strategy, model, "a", key=key)
                c2 = counters.count_tokens(strategy, model, "ab", key=key)
                c3 = counters.count_tokens(strategy, model, "abc", key=key)
                self.assertGreater(c2 - c1, 0)
                self.assertEqual(c2 - c1, c3 - c2)
                # pins the probe-minus-1 baseline: one character is one token
                self.assertEqual(
                    counters.count_tokens(strategy, model, "x", key=key), 1
                )

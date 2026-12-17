import json

from openinference.instrumentation.smolagents._wrappers import _bind_arguments, _get_input_value


def check_payment(order_id: str, method: str = "card") -> str:
    return f"{order_id}:{method}"


def test_a_keyword_argument_named_method_is_bound_to_the_traced_function() -> None:
    # A tool parameter named "method" must not collide with the helper's own first parameter
    assert json.loads(_get_input_value(check_payment, "o1", method="voucher")) == {
        "order_id": "o1",
        "method": "voucher",
    }
    assert _bind_arguments(check_payment, "o1", method="voucher") == {
        "order_id": "o1",
        "method": "voucher",
    }

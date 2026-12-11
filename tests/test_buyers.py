"""Tests for buyer normalisation and cross-document resolution."""

from invoices_manager.buyers import (
    buyer_key,
    display_name,
    is_name_like,
    learn_known_buyers,
    resolve_buyer,
)
from invoices_manager.models import InvoiceData


def test_buyer_key_ignores_order_and_case() -> None:
    assert buyer_key(name="KOWALSKA ANNA") == buyer_key(name="Anna Kowalska")


def test_display_name_title_cases_all_caps() -> None:
    assert display_name(name="ANNA  KOWALSKA") == "Anna Kowalska"
    assert display_name(name="SKLEP sp. z o.o.") == "SKLEP sp. z o.o."


def test_learn_known_buyers_needs_repeats_and_skips_seller_equals_buyer() -> None:
    parsed: list[InvoiceData] = [
        InvoiceData(buyer_name="Anna Kowalska", seller_name="A"),
        InvoiceData(buyer_name="ANNA KOWALSKA", seller_name="B"),
        InvoiceData(buyer_name="Firma XYZ", seller_name="Firma XYZ"),
        InvoiceData(buyer_name="Firma XYZ", seller_name="Firma XYZ"),
        InvoiceData(buyer_name="Jan Nowak", seller_name="C"),
    ]
    assert learn_known_buyers(parsed=parsed, extra=["Piotr Zieliński", ""]) == [
        "Anna Kowalska",
        "Piotr Zieliński",
    ]


def test_resolve_buyer_fixes_two_column_layout() -> None:
    data: InvoiceData = InvoiceData(buyer_name="SPRZEDAWCA Sp.k.", seller_name="SPRZEDAWCA Sp.k.")
    text: str = "Sprzedawca:\nNabywca:\nSPRZEDAWCA Sp.k.\nAnna Kowalska\n"
    assert resolve_buyer(data=data, text=text, known=["Anna Kowalska"]) == "Anna Kowalska"


def test_resolve_buyer_maps_superset_names_to_known() -> None:
    data: InvoiceData = InvoiceData(buyer_name="MAT-BAR Jan Nowak KOWALSKA Anna")
    assert resolve_buyer(data=data, text="", known=["Anna Kowalska"]) == "Anna Kowalska"


def test_resolve_buyer_rejects_ocr_noise() -> None:
    assert not is_name_like(name="K28921 5")
    assert resolve_buyer(data=InvoiceData(buyer_name="K28921"), text="", known=[]) is None

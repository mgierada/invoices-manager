"""Invoices manager: extract, verify and summarise Polish invoices."""


def main() -> None:
    """Console script entry point."""
    from invoices_manager.cli import app

    app()

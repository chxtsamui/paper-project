"""Business logic for managing contacts."""

from __future__ import annotations

from .contact import Contact


class ContactService:
    def __init__(self) -> None:
        self._contacts: list[Contact] = []

    def add_contact(self, name: str, phone: str, email: str = "") -> Contact:
        contact = Contact(name=name, phone=phone, email=email)
        self._contacts.append(contact)
        return contact

    def delete_contact(self, name: str) -> bool:
        for index, contact in enumerate(self._contacts):
            if contact.name == name:
                del self._contacts[index]
                return True
        return False

    def find_by_name(self, name: str) -> Contact | None:
        for contact in self._contacts:
            if contact.name == name:
                return contact
        return None

    def list_contacts(self) -> list[Contact]:
        return list(self._contacts)


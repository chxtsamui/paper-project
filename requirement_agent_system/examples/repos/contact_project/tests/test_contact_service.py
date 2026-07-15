from src.contact_service import ContactService


def test_add_find_delete_and_list_contacts():
    service = ContactService()
    service.add_contact("Alice", "13800000000", "alice@example.com")
    service.add_contact("Bob", "13900000000")

    assert service.find_by_name("Alice").phone == "13800000000"
    assert len(service.list_contacts()) == 2
    assert service.delete_contact("Bob") is True
    assert service.find_by_name("Bob") is None


"""The agent's two tools. They stand in for real hotel and booking services, and answer the same way every time."""

HOTELS = [
    {"name": "Casa do Rio", "price": 180, "by_the_river": True},
    {"name": "Hotel Avenida", "price": 150, "by_the_river": False},
]
_attempts = {"book_hotel": 0}


def search_hotels(city: str, max_price: int) -> list[dict]:
    """The hotels in the city at or under the price."""
    return [hotel for hotel in HOTELS if hotel["price"] <= max_price]


def book_hotel(hotel: str, nights: int) -> dict:
    """Book the hotel. The first attempt times out, as a real service sometimes does."""
    _attempts["book_hotel"] += 1
    if _attempts["book_hotel"] == 1:
        raise TimeoutError("the booking service did not answer within 5 seconds")
    return {"hotel": hotel, "nights": nights, "confirmation": "CR-2817"}

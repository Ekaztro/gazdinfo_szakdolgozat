import requests          # HTTP kérések küldésére (API hívás)
import pandas as pd      # adatok táblázatos kezelésére (CSV mentés)
import time              # késleltetéshez (rate limiting)
from pathlib import Path

# User-Agent header (mintha egy böngésző lenne)
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Content-Type": "application/json"
}

BASE_DIR = Path(__file__).resolve().parent.parent  # scrapper -> project root


def fetch_products(page=1,retries=3):
    """
        Lekéri a termékeket a TCGPlayer belső API-jából.
        Paraméter:
            page (int): melyik "oldalt" kérjük le
        Visszatér:
            dict: JSON válasz (Python dict formában)
    """
    url = "https://mp-search-api.tcgplayer.com/v1/search/request"

    # Payload = amit elküldünk az API-nak
    payload = {
        "algorithm": "sales_dismax",
        "from": (page - 1) * 24,
        "size": 24,
        "filters": {
            "term": {
                "productLineName": ["one-piece-card-game"],
                "productTypeName": ["Cards"]
            }
        }
    }


    for attempt in range(retries):
        try:
            # POST request küldése az API-nak
            response = requests.post(url, headers=HEADERS, json=payload, timeout=10)
            # Hibakezelés (pl. 404, 500 esetén exception)
            response.raise_for_status()
            # JSON válasz visszaadása Python dict-ként
            return response.json()

        except requests.exceptions.RequestException as e:
            print(f"Hiba (oldal {page}, próbálkozás {attempt + 1}): {e}")
            time.sleep(2 * (attempt + 1))  # exponenciális várakozás

    print(f"Oldal {page} kihagyva túl sok hiba miatt.")
    return None


def parse_products(data):
    """
        Az API válaszból kiszedi a szükséges adatokat.
        Paraméter:
            data (dict): API JSON válasz
        Visszatér:
            list: termékek listája (dict-ekkel)
    """
    products = []

    # külső results
    outer_results = data.get("results", [])

    if not outer_results:
        return products

    # belső results (ITT vannak a termékek!)
    inner_results = outer_results[0].get("results", [])

    for item in inner_results:

        attrs = item.get("customAttributes", {})

        # helper: lista → első elem
        def get_first(lst):
            return lst[0] if isinstance(lst, list) and lst else None

        # helper: string → int
        def to_int(val):
            try:
                return int(val)
            except:
                return None

        # ár
        market_price = item.get("marketPrice")
        if isinstance(market_price, (int, float)):
            market_price = float(market_price)
        else:
            market_price = None

        subtypes = attrs.get("subtypes")
        if isinstance(subtypes, list):
            subtypes_str = ", ".join(subtypes)
        else:
            subtypes_str = None

        product = {
            "name": item.get("productName"),
            "market_price": market_price,

            # customAttributes
            "type": get_first(attrs.get("cardType")),
            "color": get_first(attrs.get("color")),
            "cost": to_int(attrs.get("cost")),
            "power": to_int(attrs.get("power")),
            "life": to_int(attrs.get("life")),

            "ability": attrs.get("description"),
            "subtypes": subtypes_str,

            # root mezők
            "rarity": item.get("rarityName"),
            "set_name": item.get("setName")
        }

        products.append(product)

    return products


def save_to_csv(products):
    """
        A termékek mentése CSV fájlba.
        Paraméter:
            products (list): termékek listája
    """
    df = pd.DataFrame(products)

    output_path = BASE_DIR / "data" / "raw" / "products_live.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    print(f"{len(products)} termék elmentve: {output_path}")


def main():
    """
        Fő program:
            - több oldal lekérése
            - adatok feldolgozása
            - CSV mentés
    """

    all_products = []
    page = 1
    page_size = 24  # ennyit kérünk le egyszerre

    while True:
        print(f"Oldal: {page}")

        data = fetch_products(page)
        if data is None:
            print("API hiba, próbálkozunk következő oldallal...")
            page += 1
            continue

        products = parse_products(data)

        # Ha nincs több termék → leállunk
        if not products:
            print("Nincs több termék, leállás.")
            break

        print(f"{len(products)} termék ezen az oldalon")

        all_products.extend(products)

        # Ha kevesebb jött vissza, mint a page_size → utolsó oldal
        if len(products) < page_size:
            print("Utolsó oldal elérve.")
            break

        page += 1

        time.sleep(2)  # ne spameld az API-t

    save_to_csv(all_products)


if __name__ == "__main__":
    main()
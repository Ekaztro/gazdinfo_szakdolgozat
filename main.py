import requests          # HTTP kérések küldésére (API hívás)
import pandas as pd      # adatok táblázatos kezelésére (CSV mentés)
import time              # késleltetéshez (rate limiting)

# User-Agent header (mintha egy böngésző lenne)
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Content-Type": "application/json"
}




def fetch_products(page=1):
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

    # POST request küldése az API-nak
    response = requests.post(url, headers=HEADERS, json=payload)

    # Hibakezelés (pl. 404, 500 esetén exception)
    response.raise_for_status()

    # JSON válasz visszaadása Python dict-ként
    return response.json()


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

        name = item.get("productName")
        market_price = item.get("marketPrice")

        # ár kezelés
        if isinstance(market_price, (int, float)):
            market_price = float(market_price)
        else:
            market_price = None

        products.append({
            "name": name,
            "market_price": market_price
        })

    return products


def save_to_csv(products):
    """
        A termékek mentése CSV fájlba.
        Paraméter:
            products (list): termékek listája
    """
    df = pd.DataFrame(products)

    # data mappába mentjük
    df.to_csv("data/products.csv", index=False)

    print(f"{len(products)} termék elmentve CSV-be")


def main():
    """
        Fő program:
            - több oldal lekérése
            - adatok feldolgozása
            - CSV mentés
    """

    all_products = []

    # Hány oldalt szeretnél lekérni
    for page in range(1, 4):  # első 3 oldal

        print(f"Oldal: {page}")

        data = fetch_products(page)
        products = parse_products(data)

        print(f"{len(products)} termék ezen az oldalon")

        all_products.extend(products)

        time.sleep(1)  # API-nál nem kell 10 sec

    save_to_csv(all_products)


if __name__ == "__main__":
    main()
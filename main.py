import requests
from bs4 import BeautifulSoup
import pandas as pd
import time

# User-Agent header (mintha egy böngésző lenne)
HEADERS = {
    "User-Agent": "Mozilla/5.0"
}

# Az oldal URL-je
URL = "https://www.tcgplayer.com/search/one-piece-card-game/product?productLineName=one-piece-card-game&page=1&view=grid"


def fetch_page(url):
    """
    Letölti az oldal HTML tartalmát
    """
    response = requests.get(url, headers=HEADERS, timeout=10)

    # Ha hiba van (pl. 404, 500), exception-t dob
    response.raise_for_status()

    return response.text


def parse_products(html):
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    products = []

    for product in soup.select(".product-card"):

        # Név
        name_tag = product.select_one(".product-card__title")
        name = name_tag.text.strip() if name_tag else "N/A"

        # Market price
        price_tag = product.select_one(".product-card__market-price--value")
        price = price_tag.text.strip() if price_tag else "N/A"

        # Alternatív ár (ha nincs market price)
        listing_price_tag = product.select_one(".inventory__price-with-shipping")
        listing_price = listing_price_tag.text.strip() if listing_price_tag else "N/A"

        products.append({
            "name": name,
            "market_price": price,
            "listing_price": listing_price
        })

    return products


def save_to_csv(products):
    """
    Adatok mentése CSV-be
    """
    df = pd.DataFrame(products)

    # data mappába mentjük
    df.to_csv("data/products.csv", index=False)

    print(f"{len(products)} termék elmentve CSV-be")


def main():
    """
    Fő program
    """

    print("Oldal letöltése...")
    html = fetch_page(URL)

    print("Adatok feldolgozása...")
    products = parse_products(html)

    # Kiírás konzolra
    for p in products:
        print(p)

    # Mentés
    save_to_csv(products)

    # Crawl delay (robots.txt miatt pl.)
    time.sleep(10)


if __name__ == "__main__":
    main()
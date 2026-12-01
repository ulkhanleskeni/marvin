import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import logging

# 1. LOGGING CONFIGURATION
# Tracks the scraping process and any errors in a separate file
logging.basicConfig(
    filename='scraping_log.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


class MarvinScraper5200:
    def __init__(self):
        # Base URL for Marvin.kz books section
        self.base_url = "https://www.marwin.kz/books/?p="
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36"
        }
        self.all_books = []
        self.target_count = 5200
        self.session = requests.Session()

    def get_detailed_info(self, book_url):
        """Scrapes additional fields from the inner page of each book"""
        try:
            # Rate Limiting: Random delay to mimic human behavior
            time.sleep(random.uniform(0.6, 1.1))
            response = self.session.get(book_url, headers=self.headers, timeout=15)
            if response.status_code != 200:
                return None

            soup = BeautifulSoup(response.text, 'html.parser')

            def find_attribute(label):
                tag = soup.find('th', string=label)
                return tag.find_next_sibling('td').text.strip() if tag else "N/A"

            return {
                "Language": find_attribute("Язык"),
                "Genre": find_attribute("Жанр"),
                "ISBN": find_attribute("ISBN"),
                "Pages": find_attribute("Количество страниц"),
                "Publisher": find_attribute("Издательство")
            }
        except Exception as e:
            logging.error(f"Error on inner page {book_url}: {e}")
            return None

    def execute_scraping(self):
        page = 1
        print(f"Starting scraper... Target: {self.target_count} records.")
        logging.info(f"Process started for {self.target_count} records.")

        while len(self.all_books) < self.target_count:
            try:
                current_url = f"{self.base_url}{page}"
                response = self.session.get(current_url, headers=self.headers, timeout=20)

                if response.status_code == 404:
                    logging.warning("No more pages available.")
                    break

                response.raise_for_status()
                soup = BeautifulSoup(response.text, 'html.parser')
                products = soup.find_all('li', class_='item product product-item')

                if not products:
                    break

                for item in products:
                    if len(self.all_books) >= self.target_count:
                        break

                    # Basic data from the list page
                    title_elem = item.find('strong', class_='product name product-item-name')
                    price_elem = item.find('span', class_='price')
                    link_elem = item.find('a', class_='product-item-link')

                    if not title_elem or not link_elem:
                        continue

                    title = title_elem.text.strip()
                    price = price_elem.text.strip() if price_elem else "0"
                    link = link_elem['href']

                    # Get 5 more fields from the inner page
                    details = self.get_detailed_info(link)

                    if details:
                        # Storing 9 distinct fields (More than the required 8)
                        self.all_books.append({
                            "Record_ID": len(self.all_books) + 1,
                            "Title": title,
                            "Price_KZT": price,
                            "Source_URL": link,
                            "Language": details["Language"],
                            "Genre": details["Genre"],
                            "ISBN": details["ISBN"],
                            "Publisher": details["Publisher"],
                            "Total_Pages": details["Pages"]
                        })

                        if len(self.all_books) % 20 == 0:
                            print(f"Progress: {len(self.all_books)}/{self.target_count} saved.")
                            logging.info(f"Progress update: {len(self.all_books)} collected.")

                page += 1
                time.sleep(1.0)  # Delay to respect robots.txt rules

            except Exception as e:
                logging.error(f"Error on page {page}: {e}")
                time.sleep(5)
                continue

        self.save_to_csv()

    def save_to_csv(self):
        """Saves the final results to a structured CSV file"""
        if self.all_books:
            df = pd.DataFrame(self.all_books)
            # encoding='utf-8-sig' ensures Cyrillic characters display correctly in Excel
            df.to_csv("marvin_5200_final.csv", index=False, encoding='utf-8-sig')
            print("Successfully saved to marvin_5200_final.csv")
            logging.info("Scraping finished successfully. Data saved to CSV.")
        else:
            print("No data collected.")


if __name__ == "__main__":
    scraper = MarvinScraper5200()
    scraper.execute_scraping()

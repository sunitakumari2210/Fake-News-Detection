# Important Libraries
import requests
import re
import xml.etree.ElementTree as ET


# Fetch Latest News (No Api Key)
def get_news():
    url = "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en"

    try:
        response = requests.get(url, timeout = 5)
        root = ET.fromstring(response.content)

        articles = []

        for item in root.findall(".//item")[:10]:
            title = item.find("title").text
            link = item.find("link").text

            articles.append({
                "title": title,
                "link": link
            })

        return articles

    except Exception as e:
        print("Error fetching news:", e)
        return [{"title": "Error loading news", "link": " "}]



# Cleaning Text (For Model)
def clean_text(text):
    text = re.sub(r'[^a-z A-Z]', ' ', str(text))
    text = text.lower()
    return text
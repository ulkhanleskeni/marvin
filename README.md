Marvin Books Data Analysis Project
Project Overview
This project analyzes book data scraped from the Marvin website.  
The workflow includes web scraping, data cleaning and transformation, exploratory data analysis (EDA), data visualization, and bonus tasks such as machine learning, a Streamlit dashboard, and NLP on book titles.
The main goal of the project is to collect structured book data, prepare it for analysis, identify meaningful insights, visualize the results, and demonstrate additional analytical techniques.
What does the price of a book in a Kazakhstan online store depend on?
Do the number of pages, genre, language and publisher help explain why some books
cost more than others?
**What I learned:** I learned how to collect a large dataset (about 5,200 books) with
a scraper and turn it into a dashboard that other people can explore. I also learned
that prices differ a lot between genres, so averages alone can be misleading.
---
Data Source
The data was scraped from the Marvin books section.
Website source:
Marvin Books website
Collected fields include:
`record_id`
`title`
`price_kzt`
`source_url`
`language`
`genre`
`isbn`
`publisher`
`total_pages`
---
Project Structure
```text
project_folder/
│
├── marvin_5200_final.csv
├── marvin_5200_cleaned.csv
├── marvin_5200_eda_all_results.csv
├── marvin_5200_visualizations_captions.csv
│
├── scraper.py
├── cleaning.py
├── eda.py
├── visualization.py

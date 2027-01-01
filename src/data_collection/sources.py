
"""
UP PricePulse AI
Official Data Source Registry
"""

DATA_SOURCES = {

    "CPI_2012": {
        "publisher": "MoSPI",
        "url": "https://cpi.mospi.gov.in/",
        "frequency": "Monthly",
        "purpose": "Historical CPI analysis, 2015-2025",
        "base_year": "2012",
    },

    "CPI_2024": {
        "publisher": "MoSPI",
        "url": "https://esankhyiki.mospi.gov.in/macroindicators?product=cpi",
        "frequency": "Monthly",
        "purpose": "New CPI series and recent inflation analysis",
        "base_year": "2024",
    },

    "AGMARKNET": {
        "publisher": "Ministry of Agriculture and Farmers Welfare",
        "url": "https://data.gov.in/catalog/current-daily-price-various-commodities-various-markets-mandi",
        "frequency": "Daily",
        "purpose": "Commodity-wise mandi price analysis",
        "api_key_required": True,
    },

}

if __name__ == "__main__":
    for name, details in DATA_SOURCES.items():
        print(f"\n{name}")
        print("-" * 40)
        for key, value in details.items():
            print(f"{key}: {value}")

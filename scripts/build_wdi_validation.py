"""Build a templated validation cohort from archived WDI API responses."""

import argparse
from decimal import Decimal, ROUND_HALF_UP, localcontext
import json
from pathlib import Path


GDP_CURRENT = "NY.GDP.MKTP.CD"
GDP_REAL = "NY.GDP.MKTP.KD"
EXPORT_SHARE = "NE.EXP.GNFS.ZS"
POPULATION = "SP.POP.TOTL"
URBAN_COUNT = "SP.URB.TOTL"
URBAN_SHARE = "SP.URB.TOTL.IN.ZS"
ELECTRICITY = "EG.ELC.ACCS.ZS"
ELECTRICITY_URBAN = "EG.ELC.ACCS.UR.ZS"
ELECTRICITY_RURAL = "EG.ELC.ACCS.RU.ZS"
CEREAL_PRODUCTION = "AG.PRD.CREL.MT"
CEREAL_AREA = "AG.LND.CREL.HA"
CPI = "FP.CPI.TOTL"
INFLATION = "FP.CPI.TOTL.ZG"

UNITS = {
    GDP_CURRENT: "current US dollars", GDP_REAL: "constant 2015 US dollars",
    EXPORT_SHARE: "percent of GDP", POPULATION: "people", URBAN_COUNT: "people",
    URBAN_SHARE: "percent of population", ELECTRICITY: "percent of total population",
    ELECTRICITY_URBAN: "percent of urban population", ELECTRICITY_RURAL: "percent of rural population",
    CEREAL_PRODUCTION: "metric tonnes", CEREAL_AREA: "hectares",
    CPI: "index points (2010 = 100)", INFLATION: "annual percent",
}
PAIRS = [
    ("BRA", "MEX"), ("IDN", "VNM"), ("ZAF", "KEN"), ("PRT", "POL"), ("COL", "CHL"),
]
OTHER_PAIRS = [
    ("PER", "COL"), ("THA", "MYS"), ("MAR", "EGY"), ("POL", "GRC"), ("PHL", "VNM"),
]


def load_snapshot(directory):
    values = {}
    names = {}
    for code in UNITS:
        rows = json.loads((directory / f"{code}.json").read_text(encoding="utf-8"), parse_float=Decimal)
        for row in rows[1]:
            country, year = row["countryiso3code"], row["date"]
            if row["indicator"]["id"] != code:
                raise ValueError("Indicator is inconsistent with its snapshot file.")
            if row["value"] is not None:
                values[code, country, year] = Decimal(row["value"]), row["indicator"]["value"]
                names[country] = row["country"]["value"]
    return values, names


class Packet:
    def __init__(self, values, names, family, index):
        self.values = values
        self.names = names
        self.family = family
        self.index = index
        self.evidence = []
        self.measurements = []
        self.groups = []
        self.optional = []

    def metadata(self, code, text, required=True):
        url = f"https://databank.worldbank.org/metadataglossary/world-development-indicators/series/{code}"
        self.evidence.append({"id": f"mth-{len(self.evidence)+1}", "url": url, "text": text})
        if required:
            self.groups.append([self.evidence[-1]["id"]])

    def obs(self, code, country, year="2024", required=True, supportive=False):
        value, label = self.values[code, country, year]
        unit, name = UNITS[code], self.names[country]
        anchor = f"obs-{len(self.evidence)+1}"
        url = f"https://api.worldbank.org/v2/country/{country.lower()}/indicator/{code}?date={year}&format=json&source=2"
        meaning = f"{name}, {year}: {label}"
        number = format(value, "f")
        self.evidence.append({"id": anchor, "url": url, "text": f"World Development Indicators, {meaning}. Reported value {number} {unit}."})
        self.measurements.append({
            "id": f"n-{len(self.measurements)+1}", "evidence_id": anchor, "value": number,
            "unit": unit, "meaning": meaning,
        })
        if required:
            self.groups.append([anchor])
        elif supportive:
            self.optional.append(anchor)
        return value

    def finish(self, question, target, label, repair, value, note, digits=2):
        result = None
        if value is not None:
            places = Decimal(1).scaleb(-digits)
            rounded = value.quantize(places, rounding=ROUND_HALF_UP)
            result = {"value": str(rounded), "abs_tol": str(places/2)}
        return {
            "id": f"wdi-{self.family}-{self.index+1:02d}",
            "family": f"wdi_{self.family}",
            "question": question, "numeric_target": target, "evidence": self.evidence,
            "measurements": self.measurements,
            "gold": {"verdict": label, "required_evidence_groups": self.groups, "optional_evidence_ids": self.optional, "repair": repair, "numeric_result": result},
            "annotation_note": f"Templated question over released World Development Indicators observations. {note}",
        }


def growth(old, new):
    return (new / old - 1) * 100


def gdp(packet, countries):
    a,b=countries
    aa, bb=packet.names[a],packet.names[b]
    old_a,new_a=packet.obs(GDP_REAL,a,"2021"),packet.obs(GDP_REAL,a)
    old_b,new_b=packet.obs(GDP_REAL,b,"2021"),packet.obs(GDP_REAL,b)
    packet.obs(GDP_CURRENT,a,"2021",False,supportive=True)
    packet.obs(GDP_CURRENT,a,required=False,supportive=True)
    packet.obs(GDP_CURRENT,b,required=False,supportive=True)
    packet.obs(GDP_CURRENT,a,"2023",False)
    packet.metadata(GDP_REAL,"The WDI constant-price GDP series adjusts for changes in prices. Its figures are expressed in constant 2015 US dollars. The current-dollar series is not adjusted for price changes.")
    valid=packet.index in (1,4)
    quantity=f"{aa}'s real GDP growth from 2021 to 2024 minus {bb}'s over the same period, in percentage points to two decimals."
    basis="the constant-price GDP series of both economies" if valid else "growth of GDP in current US dollars for both economies"
    return packet.finish(
        f"A regional briefing will calculate which economy's output expanded more over 2021–2024. It proposes using {basis} and subtracting {bb}'s growth rate from {aa}'s. Does that calculation measure the stated real-output gap?",
        quantity,"valid" if valid else "invalid","none" if valid else "use_common_basis",
        growth(old_a,new_a)-growth(old_b,new_b),
        "Calculate both countries' growth in the constant-price series, then subtract the rates.",
    )


def exports(packet, countries):
    a,b=countries
    aa,bb=packet.names[a],packet.names[b]
    share_a,share_b=packet.obs(EXPORT_SHARE,a),packet.obs(EXPORT_SHARE,b)
    absent=packet.index==4
    gdp_a=packet.obs(GDP_CURRENT,a,required=not absent,supportive=absent)
    gdp_b=packet.obs(GDP_CURRENT,b,required=not absent,supportive=absent)
    packet.obs(EXPORT_SHARE,b,"2023",False)
    packet.metadata(EXPORT_SHARE,"The WDI indicator records exports of goods and services, regardless of destination, as a percentage of each country's GDP.")
    valid=packet.index in (1,3)
    if absent:
        return packet.finish(
            f"A chart needs {aa} and {bb}'s combined exports to destinations outside those two economies, as a share of their combined GDP. Can these WDI fields establish the trade share after excluding exports between them?",
            "Combined exports to destinations outside the two economies divided by combined GDP, percent.",
            "insufficient","seek_metadata",None,"The packet has national GDP and aggregate exports but no bilateral flows.")
    method="a GDP-weighted mean of the two reported shares" if valid else "an equally weighted mean of the two reported shares"
    return packet.finish(
        f"An analyst wants the sum of {aa} and {bb}'s reported goods-and-services exports as a share of combined GDP in 2024, counting each country's reported exports in full. Is {method} the correct estimate?",
        "Sum of reported exports as a percentage of combined GDP, rounded to two decimals.",
        "valid" if valid else "invalid","none" if valid else "correct_operation",
        (share_a*gdp_a+share_b*gdp_b)/(gdp_a+gdp_b),
        "GDP-weight each share using the two 2024 current-US-dollar GDP figures.",
    )


def urban(packet, countries):
    a,b=countries
    aa,bb=packet.names[a],packet.names[b]
    absent=packet.index==4
    urban_a=packet.obs(URBAN_COUNT,a)
    urban_b=packet.obs(URBAN_COUNT,b)
    pop_a=packet.obs(POPULATION,a,required=not absent,supportive=absent)
    pop_b=packet.obs(POPULATION,b,required=not absent,supportive=absent)
    packet.obs(URBAN_SHARE,a,"2023",False)
    packet.metadata(URBAN_COUNT,"WDI urban population is the number of people living in urban areas as defined by national statistical offices. The WDI population series uses a resident midyear estimate.")
    if absent:
        return packet.finish(
            f"Can the reported urban counts for {aa} and {bb} recover their combined urban population share under a new single settlement-density threshold, applied identically to both countries?",
            "Combined urban population share under the proposed uniform density cutoff, percent.",
            "insufficient","seek_metadata",None,
            "A harmonized settlement classification or the underlying grid population and cutoff are needed.",
        )
    valid=packet.index in (0,3)
    method=("summing the two national urban counts and dividing by the sum of the national populations"
            if valid else "averaging the two national urban shares with equal country weights")
    return packet.finish(
        f"Keeping each country's published definition, a report wants the urban share of the combined midyear population of {aa} and {bb} in 2024. Does {method} recover that share?",
        "Combined share under the reported national classifications, percent to two decimals.",
        "valid" if valid else "invalid","none" if valid else "correct_operation",
        100*(urban_a+urban_b)/(pop_a+pop_b),
        "Sum the two reported urban populations and divide by total population.",
    )


def electricity(packet, countries):
    a,b=countries
    aa,bb=packet.names[a],packet.names[b]
    rate_a,rate_b=packet.obs(ELECTRICITY,a),packet.obs(ELECTRICITY,b)
    pop_a,pop_b=packet.obs(POPULATION,a),packet.obs(POPULATION,b)
    packet.obs(ELECTRICITY_URBAN,a,required=False,supportive=True)
    packet.obs(ELECTRICITY_RURAL,b,required=False,supportive=True)
    packet.obs(ELECTRICITY,b,"2023",False)
    packet.metadata(ELECTRICITY,"The national electricity-access indicator is the percentage of the entire population with access. Rural and urban access indicators use their respective subgroup populations.")
    valid=packet.index in (1,4)
    method="both countries' national access percentages and their corresponding total populations" if valid else "the urban access percentage for the first country and the rural percentage for the second, each multiplied by its total population"
    return packet.finish(
        f"A brief needs the difference in the implied number of residents with electricity access between {aa} and {bb} in 2024. Is it justified to use {method}?",
        f"Implied national residents with access in {aa} minus {bb}, in millions of people, rounded to two decimals.",
        "valid" if valid else "invalid","none" if valid else "harmonize_definition",
        (rate_a*pop_a-rate_b*pop_b)/Decimal(100_000_000),
        "Multiply each national rate by the matching country-year total population; convert to millions.",
    )


def cereals(packet, countries):
    a,b=countries
    aa,bb=packet.names[a],packet.names[b]
    prod_a,prod_b=packet.obs(CEREAL_PRODUCTION,a),packet.obs(CEREAL_PRODUCTION,b)
    area_a,area_b=packet.obs(CEREAL_AREA,a),packet.obs(CEREAL_AREA,b)
    packet.obs(CEREAL_PRODUCTION,b,"2023",False)
    packet.metadata(CEREAL_AREA,"The WDI cereals area indicator records harvested area for cereals harvested as dry grain. The cereal production indicator refers to dry grain rather than crops harvested for hay, silage, or grazing.")
    valid=packet.index in (0,3)
    method="divide total production by total harvested area" if valid else "calculate the two yields and give them equal weight regardless of harvested area"
    return packet.finish(
        f"A farm comparison wants the pooled 2024 cereal yield across {aa} and {bb}, where each harvested hectare has equal weight. Is the proposed procedure to {method} appropriate?",
        "Pooled cereal production in tonnes per harvested hectare, rounded to two decimals.",
        "valid" if valid else "invalid","none" if valid else "correct_operation",
        (prod_a+prod_b)/(area_a+area_b),
        "Divide summed tonnes by summed harvested hectares. Exclude prior-year distractor.",
    )


def cpi(packet, countries):
    a,b=countries
    aa,bb=packet.names[a],packet.names[b]
    old_a,new_a=packet.obs(CPI,a,"2023"),packet.obs(CPI,a)
    old_b,new_b=packet.obs(CPI,b,"2023"),packet.obs(CPI,b)
    packet.obs(CPI,a,"2022",False)
    packet.metadata(CPI,"The index tracks price movements of a national consumer basket relative to its reference period. Index levels are relative to each series' own basket and base.")
    valid=packet.index in (0,3)
    method=("subtract percentage changes in the two index series from 2023 to 2024"
            if valid else "subtract the two countries' 2024 index levels")
    return packet.finish(
        f"A presentation wants the gap between published local consumer price growth in {aa} and {bb} from 2023 to 2024. Can it {method} to obtain that growth-rate gap?",
        f"Published local CPI growth in {aa} minus {bb}, in percentage points to two decimals.",
        "valid" if valid else "invalid","none" if valid else "correct_operation",
        growth(old_a,new_a)-growth(old_b,new_b),
        "Compute percentage growth separately within each national index series.",
    )


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    values,names=load_snapshot(args.snapshot)
    tasks=(("gdp",gdp,PAIRS),("exports",exports,OTHER_PAIRS),("urban",urban,PAIRS),
           ("electricity",electricity,OTHER_PAIRS),("cereals",cereals,PAIRS),("cpi",cpi,OTHER_PAIRS))
    with localcontext() as ctx:
        ctx.prec=40
        cases=[builder(Packet(values,names,family,index),pair)
               for family,builder,pairs in tasks for index,pair in enumerate(pairs)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w",encoding="utf-8") as stream:
        for case in cases:
            stream.write(json.dumps(case,ensure_ascii=False,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

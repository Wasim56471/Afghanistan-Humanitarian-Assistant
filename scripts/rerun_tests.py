# Re-run test set — questions extracted from the last results review (55 questions)
rerun_tests = [
    "How much rain did Herat receive in 2023?",
    "What is the age and sex breakdown of Afghan refugees living abroad?",
    "What is the age and sex breakdown of displaced people inside Afghanistan?",
    "How many refugees in Afghanistan found a durable solution?",
    "How many people were in need in Badakhshan in 2025?",
    "How many people needed humanitarian aid in Afghanistan in 2024?",
    "How many people need humanitarian assistance in Afghanistan in 2025?",
    "How many people are expected to need aid in Afghanistan in 2026?",
    "How much humanitarian funding did Afghanistan receive from the United States?",
    "How much internal humanitarian funding was recorded in Afghanistan?",
    "Which markets does WFP monitor in Herat?",
    "Which province has the most concerning food market conditions?",
    "How much rain did Herat receive in June 2023?",
    "Which areas of Afghanistan are flagged for agricultural stress?",
    "How many people were killed by natural disasters in Afghanistan in 2023?",
    "How many districts are in Herat province?",
    "Which country hosts the most Afghan refugees?",
    "Has the number of refugees living in Afghanistan increased or decreased over time?",
    "What share of displaced people in Afghanistan are women?",
    "Which country received the most Afghan asylum applications?",
    "What is the overall acceptance rate of Afghan asylum claims?",
    "What share of asylum decisions in Afghanistan were positive?",
    "What is the most common durable solution for Afghan refugees?",
    "Is the number of durable solutions in Afghanistan rising over time?",
    "Which provinces were hit hardest by climate shocks in mid-2025?",
    "Which province is the most climate-vulnerable in 2026?",
    "Which province has the most people in need in 2026?",
    "Which province received the most returning Afghans in 2026?",
    "Which sector has the highest number of people in need in 2025?",
    "Which cluster has the largest target population in 2026?",
    "Which province had the most attacks on civilians?",
    "Which province had the most protests?",
    "Which donor gave the most humanitarian funding to Afghanistan?",
    "How has internal humanitarian funding in Afghanistan changed over the years?",
    "Which cluster required the most funding?",
    "Which district had the most aid organisations in the second quarter of 2024?",
    "Which sector had the most organisations working in early 2025?",
    "Which province had the most aid organisations at the end of 2025?",
    "Which sector had the most organisations working in early 2026?",
    "Which sector had the most organisations with operational capacity in mid-2024?",
    "Which province had the greatest response capacity at the end of 2025?",
    "What percentage of Afghanistan's population faced crisis-level food insecurity?",
    "Which province has the worst food insecurity?",
    "Which area faces the most severe food insecurity?",
    "Which province has the most WFP-monitored markets?",
    "How have national food market conditions changed recently?",
    "Which province has the most stressed food market?",
    "Which province received the least rainfall in 2023?",
    "How many areas are flagged as agricultural hotspots?",
    "What type of natural disaster caused the most deaths in 2023?",
    "How many districts does Afghanistan have in total?",
    "Which age group is the largest in Afghanistan's 2021 population?",
    "Which district has the largest population in 2026?",
    "Has primary school enrolment in Afghanistan increased or decreased over time?",
    "How has the number of health workers in Afghanistan changed over time?",
]

print(f"{len(rerun_tests)} questions")

# Example runner (uncomment in your notebook):
# for q in rerun_tests:
#     out = ask(q)
#     print("="*90)
#     print(q)
#     print(out["answer"])
#     print("route:", out.get("route"), "| datasets:", out.get("datasets"))

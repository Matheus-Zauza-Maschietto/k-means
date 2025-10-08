import stylo_metrix as sm

texts = ["In our modern world, there are many factors that place the wellbeing of the planet in jeopardy.", 
         "While some people have the opinion that environmental problems are just a natural occurrence, others believe that human beings have a huge impact on the environment.",
         "Regardless of your viewpoint, take into consideration the following factors that place our environment as well as the planet Earth in danger."]

stylo = sm.StyloMetrix('en') # define langauge, one of ('de','en', 'pl', 'ru', 'ukr')
metrics = stylo.transform(texts)

with open('output.csv', 'w') as f:
    f.write(metrics.to_csv(index=False))
    
print(metrics)
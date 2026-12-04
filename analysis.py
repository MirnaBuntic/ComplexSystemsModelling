import numpy as np
import matplotlib.pyplot as plt

allBaselineResults = []
allEvolvedResults = []
allFitnessHistories = []
allBestCandidates = []
allImprovements = []

#Experiment data
for experiment in range(1, 6):

    data = np.load(f"experiments/experiment_{experiment}.npz")

    allBaselineResults.append(data["baselineResults"])
    allEvolvedResults.append(data["evolvedResults"])
    allFitnessHistories.append(data["fitnessHistory"])
    allBestCandidates.append(data["bestCandidate"])
    allImprovements.append(float(data["improvement"]))

    data.close()

    print("Experiment", experiment, "loaded")


#Overall statistics
baselineMean = np.mean(allBaselineResults)
baselineStd = np.std(allBaselineResults, ddof=1)

evolvedMean = np.mean(allEvolvedResults)
evolvedStd = np.std(allEvolvedResults, ddof=1)

#Min and max
baselineMin = np.min(allBaselineResults)
baselineMax = np.max(allBaselineResults)

evolvedMin = np.min(allEvolvedResults)
evolvedMax = np.max(allEvolvedResults)

#Mean and standard deviation
meanImprovement = np.mean(allImprovements)
stdImprovement = np.std(allImprovements, ddof=1)


print("\nOVERALL STATISTICS")

print("\nRandom vaccination:")
print("Mean:", baselineMean)
print("Standard deviation:", baselineStd)
print("Minimum:", baselineMin)
print("Maximum:", baselineMax)

print("\nEvolved vaccination:")
print("Mean:", evolvedMean)
print("Standard deviation:", evolvedStd)
print("Minimum:", evolvedMin)
print("Maximum:", evolvedMax)

print("\nImprovement:")
print("Mean improvement (%):", meanImprovement)
print("Standard deviation (percentage points):", stdImprovement)

#Statistics for each experiment
for i in range(5):

    print("\nEXPERIMENT", i + 1)

    print("\nRandom vaccination:")
    print("Mean:", np.mean(allBaselineResults[i]))
    print("Standard deviation:", np.std(allBaselineResults[i], ddof=1))
    print("Minimum:", np.min(allBaselineResults[i]))
    print("Maximum:", np.max(allBaselineResults[i]))

    print("\nEvolved vaccination:")
    print("Mean:", np.mean(allEvolvedResults[i]))
    print("Standard deviation:", np.std(allEvolvedResults[i], ddof=1))
    print("Minimum:", np.min(allEvolvedResults[i]))
    print("Maximum:", np.max(allEvolvedResults[i]))

    print("\nImprovement (%):", allImprovements[i])


meanFitness = np.mean(allFitnessHistories, axis=0)

#Plot fitness (evolved)
plt.figure(figsize=(10, 6))

for i in range(5):
    plt.plot(
        allFitnessHistories[i],
        label=f"Experiment {i + 1}",
        alpha=0.5
    )

plt.plot(
    meanFitness,
    color="black",
    linewidth=2,
    label="Mean fitness"
)

plt.xlabel("Generation")
plt.ylabel("Best fitness (mean cumulative infections)")
plt.title("Fitness development over generations")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/fitness_development.png", dpi=300)

#Boxplot (baseline vs evolved)
baselineResults = np.concatenate(allBaselineResults)
evolvedResults = np.concatenate(allEvolvedResults)

plt.figure(figsize=(8, 6))

plt.boxplot(
    [baselineResults, evolvedResults],
    tick_labels=["Random vaccination", "Evolved vaccination"],
    showmeans=True
)

plt.ylabel("Cumulative infection events")
plt.title("Comparison of vaccination strategies")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("figures/vaccination_comparison.png", dpi=300)


#Plot improvement for each experiment
plt.figure(figsize=(8, 6))

plt.bar(range(1, 6), allImprovements)

plt.axhline(
    meanImprovement,
    color="black",
    linestyle="--",
    label="Mean improvement"
)

plt.xlabel("Experiment")
plt.ylabel("Improvement (%)")
plt.title("Improvement of evolved vaccination")
plt.xticks(range(1, 6))
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("figures/improvement.png", dpi=300)


plt.show()
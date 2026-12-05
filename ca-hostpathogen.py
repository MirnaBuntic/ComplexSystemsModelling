from pylab import *
import numpy as np

#Model parameters
width = 50
height = 50
initialInfections = 25
infectionRate = 0.85
regrowthRate = 0.15
maxSteps = 100
vaccinationRate = 0.20

#Cell states
EMPTY = 0
HEALTHY = 1
INFECTED = 2
VACCINATED = 3

def random_vaccination():
    totalCells = width * height
    vaccinationBudget = int(totalCells * vaccinationRate) #500

    vaccinatedCells = np.random.choice(
        totalCells,
        size=vaccinationBudget,
        replace=False
    )

    return vaccinatedCells

def initialize(vaccinatedCells=None):
    global time, config, nextConfig

    time = 0

    #Grid of healthy individuals
    config = np.full((height, width), HEALTHY)

    #Vaccination
    if vaccinatedCells is None:
        vaccinatedCells = random_vaccination()

    config.flat[vaccinatedCells] = VACCINATED 

    unvaccinatedCells = []

    for cell in range(width * height):
        if cell not in vaccinatedCells:
            unvaccinatedCells.append(cell)

    #Infections
    infectedCells = np.random.choice(
        unvaccinatedCells,
        size=initialInfections,
        replace=False
    )

    config.flat[infectedCells] = INFECTED

    #New grid for next time step
    nextConfig = np.zeros_like(config)


def update():
    global time, config, nextConfig

    time += 1

    for x in range(width):
        for y in range(height):
            state = config[y, x]

            #Regrowth
            if state == EMPTY:
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        if config[(y+dy)%height, (x+dx)%width] == HEALTHY or config[(y+dy)%height, (x+dx)%width] == VACCINATED:
                            if random() < regrowthRate:
                                state = HEALTHY
            #Infection
            elif state == HEALTHY:
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        if config[(y+dy)%height, (x+dx)%width] == INFECTED:
                            if random() < infectionRate:
                                state = INFECTED

            elif state == INFECTED:
                state = EMPTY

            elif state == VACCINATED:
                state = VACCINATED

            nextConfig[y, x] = state

    config, nextConfig = nextConfig, config

def run_simulation(vaccinatedCells=None):
    initialize(vaccinatedCells)

    #Count initial infections
    totalInfections = int(np.count_nonzero(config == INFECTED))

    #Run the epidemic simulation
    for step in range(maxSteps):
        update()

        newInfections = np.count_nonzero(config == INFECTED)
        totalInfections += newInfections

        if newInfections == 0:
            break

    return totalInfections

def run_baseline(runs):
    results = []

    for i in range(runs):
        totalInfections = run_simulation()

        results.append(totalInfections)

        print("Run", i + 1, "- Infections:", totalInfections)

    print("Baseline results:")
    print("Mean:", np.mean(results))
    print("Standard deviation:", np.std(results, ddof=1))

    return results

def fitness(vaccinatedCells, runs=5):
    results = []

    for i in range(runs):
        results.append(run_simulation(vaccinatedCells))

    return float(np.mean(results))

def mutate(vaccinatedCells, swaps=3):

    mutatedCells = vaccinatedCells.copy()

    #Unvaccinated cells
    unvaccinatedCells = np.setdiff1d(
        np.arange(width * height),
        vaccinatedCells
    )

    #Vaccinations to replace
    positions = np.random.choice(
        len(mutatedCells),
        size=swaps,
        replace=False
    )

    #New vaccination locations
    newCells = np.random.choice(
        unvaccinatedCells,
        size=swaps,
        replace=False
    )

    mutatedCells[positions] = newCells

    return mutatedCells

def selection(candidates, fitnessValues):

    bestIndex = np.argmin(fitnessValues)

    return candidates[bestIndex], fitnessValues[bestIndex]

def evolve(generations=30, candidateCount=5, swaps=3, runs=5):

    #Create initial population
    candidates = []

    for i in range(candidateCount):
        candidates.append(random_vaccination())

    #Evaluate initial population
    fitnessValues = []

    for candidate in candidates:
        fitnessValues.append(fitness(candidate, runs))

    #Initial selection
    parent, parentFitness = selection(candidates, fitnessValues)

    fitnessHistory = [parentFitness]

    print("Initial fitness:", parentFitness)

    #Evolution
    for generation in range(generations):

        #Include parent
        candidates = [parent]

        #Generate offspring
        for i in range(candidateCount - 1):
            offspring = mutate(parent, swaps)
            candidates.append(offspring)

        #Evaluate candidates
        fitnessValues = []

        for candidate in candidates:
            fitnessValues.append(fitness(candidate, runs))

        #Selection
        parent, parentFitness = selection(
            candidates,
            fitnessValues
        )

        fitnessHistory.append(parentFitness)

        print("Generation", generation + 1,
              "- Fitness:", parentFitness)

    return parent, fitnessHistory

def run_evolve(vaccinatedCells, runs=5):
    results = []

    for i in range(runs):
        totalInfections = run_simulation(vaccinatedCells)

        results.append(totalInfections)

        print("Run", i + 1, "- Infections:", totalInfections)

    print("Evolved results:")
    print("Mean:", np.mean(results))
    print("Standard deviation:", np.std(results, ddof=1))

    return results


evaluationRuns = 30

for experiment in range(1, 6):

    print("\nExperiment", experiment)

    #Evolution
    np.random.seed(100 + experiment)
    bestCandidate, fitnessHistory = evolve()

    #Baseline evaluation
    np.random.seed(200 + experiment)
    print("\nRandom vaccination:")
    baselineResults = run_baseline(evaluationRuns)

    #Evolved strategy evaluation
    np.random.seed(300 + experiment)

    print("\nEvolved vaccination:")
    evolvedResults = run_evolve(bestCandidate, evaluationRuns)

    #Compare vaccination strategies
    baselineMean = np.mean(baselineResults)
    evolvedMean = np.mean(evolvedResults)

    improvement = ((baselineMean - evolvedMean) / baselineMean) * 100

    print("\nImprovement (%):", improvement)

    
    #Save experiment results
    np.savez(
        f"experiments/experiment_{experiment}.npz",
        baselineResults=baselineResults,
        evolvedResults=evolvedResults,
        fitnessHistory=fitnessHistory,
        bestCandidate=bestCandidate,
        improvement=improvement
    )



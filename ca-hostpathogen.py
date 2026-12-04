import pycxsimulator
import matplotlib
from pylab import *
import numpy as np
from matplotlib.colors import ListedColormap

# Model parameters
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
    vaccinationBudget = int(totalCells * vaccinationRate)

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

    unvaccinatedCells = np.flatnonzero(config == HEALTHY)

    #Infections
    infectedCells = np.random.choice(
        unvaccinatedCells,
        size=initialInfections,
        replace=False
    )

    config.flat[infectedCells] = INFECTED

    #New grid for next time step
    nextConfig = np.zeros_like(config)

def observe():
    cla()

    colors = ListedColormap([
        'blue',
        'green',
        'red',
        'purple'
    ])

    imshow(config, vmin = 0, vmax = 3, cmap = colors, interpolation='nearest')
    axis('image')
    title('t = ' + str(time))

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
                        neighbor = config[(y+dy)%height, (x+dx)%width]

                        if neighbor == HEALTHY or neighbor == VACCINATED:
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

    infectionHistory = []

    #Count initial infections
    infectedCount = int(np.count_nonzero(config == INFECTED))
    infectionHistory.append(infectedCount)

    #Run the epidemic simulation
    for step in range(maxSteps):

        if infectedCount == 0:
            break

        update()

        infectedCount = int(np.count_nonzero(config == INFECTED))
        infectionHistory.append(infectedCount)

    cumulativeInfections = sum(infectionHistory)

    return cumulativeInfections, infectionHistory

def run_baseline(runs=5):
    results = []

    for i in range(runs):
        totalInfections, history = run_simulation()

        results.append(totalInfections)

        print("Run", i + 1, "- Infections:", totalInfections)

    print("Mean infections:", np.mean(results))
    print("Standard deviation:", np.std(results, ddof=1))

    return results

def fitness(vaccinatedCells, runs=5):
    results = []

    for i in range(runs):
        totalInfections, history = run_simulation(vaccinatedCells)

        results.append(totalInfections)

    return float(np.mean(results))

def mutate(vaccinatedCells, swaps=3):

    mutatedCells = vaccinatedCells.copy()

    #Unvaccinated cells
    allCells = np.arange(width * height)
    unvaccinatedCells = np.setdiff1d(allCells, vaccinatedCells)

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

def select_best_candidate(population, fitnessValues):

    bestIndex = np.argmin(fitnessValues)
    bestCandidate = population[bestIndex]
    bestFitness = fitnessValues[bestIndex]

    return bestCandidate, bestFitness

def evolve(generations=30, populationSize=5, fitnessRuns=5):

    population = []

    for i in range(populationSize):
        population.append(random_vaccination())

    fitnessHistory = []

    for generation in range(generations + 1):

        #Evaluate population
        fitnessValues = []

        for candidate in population:
            fitnessValue = fitness(candidate, runs=fitnessRuns)
            fitnessValues.append(fitnessValue)

        bestCandidate, bestFitness = select_best_candidate(
            population, fitnessValues
        )

        fitnessHistory.append(bestFitness)

        print("Generation", generation,
              "- Best fitness:", bestFitness)

        if generation == generations:
            break

        #Create next generation
        population = [bestCandidate]

        #Create 4 mutated candidates
        for i in range(populationSize - 1):
            population.append(mutate(bestCandidate))

    return bestCandidate, fitnessHistory

def run_evolve(vaccinatedCells, runs=5):
    results = []

    for i in range(runs):
        totalInfections, history = run_simulation(vaccinatedCells)

        results.append(totalInfections)

        print("Run", i + 1, "- Infections:", totalInfections)

    print("Mean infections:", np.mean(results))
    print("Standard deviation:", np.std(results, ddof=1))

    return results

#pycxsimulator.GUI().start(func=[initialize, observe, update])

#baseLineResults = run_baseline(5)

for experiment in range(1, 6):

    print("\nExperiment", experiment)

    #Evolution
    np.random.seed(100 + experiment)

    bestCandidate, fitnessHistory = evolve(
        generations=30,
        populationSize=5,
        fitnessRuns=5
    )

    #Baseline evaluation
    np.random.seed(200 + experiment)

    print("\nRandom vaccination:")
    baselineResults = run_baseline(30)

    #Evolved strategy evaluation
    np.random.seed(300 + experiment)

    print("\nEvolved vaccination:")
    evolvedResults = run_evolve(bestCandidate, runs=30)

    #Compare vaccination strategies
    baselineMean = np.mean(baselineResults)
    evolvedMean = np.mean(evolvedResults)

    improvement = ((baselineMean - evolvedMean) / baselineMean) * 100

    print("\nImprovement (%):", improvement)

    
    # Save experiment results
    np.savez(
        f"experiments/experiment_{experiment}.npz",
        baselineResults=baselineResults,
        evolvedResults=evolvedResults,
        fitnessHistory=fitnessHistory,
        bestCandidate=bestCandidate,
        improvement=improvement
    )



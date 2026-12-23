import time
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parent


def load_arrays(path):
    arrays = {}
    with open(path, "r") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, data = line.split(":", 1)
            rows = [[int(v) for v in row.split(",")] for row in data.split(";")]
            arrays[name.strip()] = np.array(rows[0] if len(rows) == 1 else rows)
    return arrays


def save_array(path, name, array):
    rows = np.atleast_2d(array)
    text = "; ".join(",".join(str(v) for v in row) for row in rows)
    with open(path, "w") as file:
        file.write(f"{name}: {text}\n")


def title(text):
    print(f"\n===== {text} =====")


def main():
    arrays = load_arrays(FOLDER / "arrays.txt")
    marks, bonus, numbers = arrays["marks"], arrays["bonus"], arrays["numbers"]

    title("Array creation")
    print("marks (from file):\n", marks)
    print("zeros:\n", np.zeros((2, 3)))
    print("arange:", np.arange(0, 10, 2))
    print("linspace:", np.linspace(0, 1, 5))

    title("Indexing and slicing")
    print("First student:", marks[0])
    print("Student 2, subject 3:", marks[1, 2])
    print("Second subject:", marks[:, 1])
    print("First two rows:\n", marks[:2])
    print("Marks above 80:", marks[marks > 80])

    title("Mathematical operations")
    print("Add 5:\n", marks + 5)
    print("Double:\n", marks * 2)
    print("Square root of numbers:", np.round(np.sqrt(numbers), 2))

    title("Axis-wise and statistical operations")
    print("Total per student:", marks.sum(axis=1))
    print("Average per subject:", marks.mean(axis=0))
    print("Mean:", round(marks.mean(), 2))
    print("Median:", np.median(marks))
    print("Std deviation:", round(marks.std(), 2))
    print("Min / Max:", marks.min(), "/", marks.max())

    title("Reshaping")
    print("3 x 4:\n", numbers.reshape(3, 4))
    print("2 x 2 x 3:\n", numbers.reshape(2, 2, 3))
    print("Transpose of marks:\n", marks.T)

    title("Broadcasting")
    print("Bonus added to every student:\n", marks + bonus)

    title("Save and load")
    result = marks + bonus
    save_array(FOLDER / "result.txt", "result", result)
    print("Loaded from result.txt:\n", load_arrays(FOLDER / "result.txt")["result"])
    np.save(FOLDER / "result.npy", result)
    print("Loaded from result.npy:\n", np.load(FOLDER / "result.npy"))

    title("NumPy vs Python list performance")
    size = 1_000_000
    py_list = list(range(size))
    np_array = np.arange(size)

    start = time.perf_counter()
    [x * 2 for x in py_list]
    list_time = time.perf_counter() - start

    start = time.perf_counter()
    np_array * 2
    numpy_time = time.perf_counter() - start

    print(f"Python list: {list_time:.4f} s")
    print(f"NumPy array: {numpy_time:.4f} s")
    print(f"NumPy was about {list_time / numpy_time:.1f} times faster")


if __name__ == "__main__":
    main()

import urllib.request, os
os.makedirs("instances", exist_ok=True)
urls = [
    "https://raw.githubusercontent.com/grocero/qaoa-max2sat-qiskit/main/instances/uf20-010.cnf",
    "https://raw.githubusercontent.com/grocero/qaoa-max2sat-qiskit/main/instances/uf50-020.cnf",
    "https://raw.githubusercontent.com/grocero/qaoa-max2sat-qiskit/main/instances/uf75-035.cnf",
    "https://raw.githubusercontent.com/grocero/qaoa-max2sat-qiskit/main/instances/uf100-040.cnf",
    "https://raw.githubusercontent.com/grocero/qaoa-max2sat-qiskit/main/instances/uuf100-040.cnf",
    "https://raw.githubusercontent.com/grocero/qaoa-max2sat-qiskit/main/instances/flat100-50.cnf",
]
for url in urls:
    fname = "instances/" + url.split("/")[-1]
    urllib.request.urlretrieve(url, fname)
    print(f"Downloaded {fname}")
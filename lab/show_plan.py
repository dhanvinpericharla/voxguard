import sys

sys.path.insert(0, "/voxguard/lab")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 24000
sys.argv = ["x"]
import windows

for sp, n in (("train", N), ("val", 1300), ("dev", 0)):
    P = windows.plan(n, sp)
    print(
        sp,
        len(P),
        P.groupby("label").size().to_dict(),
        "people",
        P[P.label == 0].person.nunique(),
        "clips",
        P.id.nunique(),
    )
    print("   AI", P[P.label == 1].groupby("family").size().sort_values(ascending=False).to_dict())
    print("   people", P[P.label == 0].groupby("source").size().to_dict())
    print("   ways", P.kind.value_counts().to_dict())

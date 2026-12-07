"""Regression checks for the cap logic and the frozen stability-window rule."""
from go1study.project import config
from go1study.scheduler import CapScheduler


def main():
    settings=config()
    c=settings["course"]
    fixed=CapScheduler(c,"fixed")
    global_=CapScheduler(c,"global")
    split=CapScheduler(c,"speed")
    for item in (fixed,global_,split):
        for _ in range(40):
            item.register(0,True,True)
            item.register(1,False,True)
            item.register(2,True,False)
        assert item.maybe_update(24) is None
    assert fixed.maybe_update(25).acted==[False,False,False]
    assert global_.maybe_update(25).acted==[False,False,False]
    local=split.maybe_update(25)
    assert local.acted==[True,True,False]
    assert abs(local.current[0]-.9)<1e-6 and abs(local.current[1]-.3)<1e-6
    assert list(split.counts)==[0,0,0]
    for _ in range(32):
        global_.register(2,True,True)
    update=global_.maybe_update(50)
    assert update.acted==[True,True,True]
    assert all(abs(cap-.6)<1e-6 for cap in update.current)
    print("Cap cadence, exposure gate, local/global comparison and bounds passed")


if __name__=="__main__":
    main()


from fit import *
if __name__=='__main__':
    for arm in ('Bi','Local','Fixed'):
        fit(int(sys.argv[1]),30,arm)

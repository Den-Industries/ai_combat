"""Windows stand-in for the Unix `pwd` module that SearXNG imports (only to name the user of a socket): one fake entry."""
import getpass
from collections import namedtuple

struct_passwd = namedtuple("struct_passwd", "pw_name pw_passwd pw_uid pw_gid pw_gecos pw_dir pw_shell")


def getpwuid(uid):
    return struct_passwd(getpass.getuser(), "x", uid, uid, "", "", "")


def getpwnam(name):
    return struct_passwd(name, "x", 0, 0, "", "", "")

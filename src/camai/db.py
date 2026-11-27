"""SQLAlchemy engine, session factory, and schema/seed initialisation."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import resources

from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    pass


def make_engine(url: str) -> Engine:
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(engine: Engine, factory: sessionmaker[Session], seed_jobs: bool = True) -> None:
    from camai.models import Job  # noqa: F401  (registers tables on Base.metadata)

    Base.metadata.create_all(engine)
    if not seed_jobs:
        return
    with session_scope(factory) as session:
        if session.scalar(select(Job.id).limit(1)) is not None:
            return
        raw = resources.files("camai.data").joinpath("jobs.json").read_text(encoding="utf-8")
        for item in json.loads(raw):
            session.add(Job(**item))

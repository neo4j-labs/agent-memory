import asyncio

from neo4j_agent_memory import RemoteError
from desk import open_desk


async def main():
    async with open_desk() as (cache, remote):
        try:
            await cache.slices.pull(remote, users=["sam"])
        except RemoteError as error:
            if error.status != 403:
                raise
            print("Pull for sam refused", error.status)
        else:
            raise AssertionError("The server still allows a pull for sam")


asyncio.run(main())
